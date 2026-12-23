"""Observation ingest orchestration: register series, backfill, live, rollup,
catchment. Glue between HA, the pure series logic and the database."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta

import pandas as pd

from nevis_forecast.config import Secrets, Settings
from nevis_forecast.db import Database, ObsRow
from nevis_forecast.timeutil import utcnow
from nevis_forecast.units import CANONICAL, mm_to_in, to_canonical

from . import catchment as catch
from .ha_client import HAClient, HAEntityMissing, HATokenError, hourly_statistics, live_states, sleep_backoff
from .series import backfill_window, dropouts, hourly_rollup, increments, mask_stale, parse_state, stale_intervals

log = logging.getLogger(__name__)


def history_to_rows(history: dict[str, list[tuple[datetime, str]]], series_ids: dict[str, int]) -> list[ObsRow]:
    rows = []
    for eid, changes in history.items():
        sid = series_ids.get(eid)
        if sid is None:
            continue
        for ts, state in changes:
            value, raw = parse_state(state)
            rows.append(ObsRow(sid, ts, value, raw))
    return rows


def gauge_history_key(key: str) -> str:
    """Where HA's long-term hourly statistics of a gauge are stored."""
    return f"{key}_ltstats"


CATCHMENT_KEYS =("rain_today", "cistern_caught_today", "cistern_volume")


def catchment_missing_keys(ha) -> list[str]:
    have = {e.key for e in ha.entities}
    return [k for k in CATCHMENT_KEYS if k not in have]


class Ingestor:
    def __init__(self, settings: Settings, db: Database, client: HAClient, base_url: str, token: str):
        self.s = settings
        self.ha = settings.home_assistant
        self.db = db
        self.client = client
        self._base_url = base_url
        self._token = token
        self.series_ids: dict[str, int] = {}
        # Called with (ok, detail) when live ingest connects; lets the service
        # clear a stale failure from status.json.
        self.on_status = lambda ok, detail: None

    @classmethod
    def from_env(cls, settings: Settings, db: Database, secrets: Secrets | None = None) -> "Ingestor":
        secrets = secrets or Secrets()
        url, token = secrets.require_ha()
        client = HAClient(url, token, max_skew_s=settings.home_assistant.max_clock_skew_seconds)
        return cls(settings, db, client, url, token)

    @property
    def entity_ids(self) -> list[str]:
        return [e.entity_id for e in self.ha.entities]

    def check_entities(self) -> dict[str, str | None]:
        """Return {entity_id: unit} for every configured entity, or raise
        listing ALL missing ones at once."""
        units, missing = {}, []
        for spec in self.ha.entities:
            try:
                units[spec.entity_id] = self.client.unit_of(spec.entity_id)
            except HAEntityMissing:
                missing.append(f"{spec.key} → {spec.entity_id}")
        if missing:
            raise HAEntityMissing(
                "these entities in settings.yaml do not exist in Figtree HA:\n  " + "\n  ".join(missing)
            )
        return units

    def register_series(self) -> None:
        units = self.check_entities()
        for spec in self.ha.entities:
            self.series_ids[spec.entity_id] = self.db.upsert_series(
                self.ha.source_name, spec, units.get(spec.entity_id)
            )

    def backfill(self, start: datetime, end: datetime) -> int:
        """Idempotent: re-running over the same window inserts nothing new.
        Coverage is recorded per chunk only after that chunk is stored."""
        if not self.series_ids:
            self.register_series()
        total = 0
        chunk = timedelta(hours=self.ha.backfill_chunk_hours)
        for c0, c1, hist in self.client.history_chunked(self.entity_ids, start, end, chunk):
            n = self.db.insert_observations(history_to_rows(hist, self.series_ids))
            self.db.add_coverage(self.ha.source_name, "backfill", c0, c1)
            log.info("backfill %s → %s: %d new rows", c0.isoformat(), c1.isoformat(), n)
            total += n
        return total

    def gauge_history(self, start: datetime, end: datetime) -> tuple[str, int]:
        """Hourly rain before the raw record began, from HA's long-term
        statistics of the scored gauge's rain-rate sensor (hourly mean rate x
        1 h = the hour's rain). Stored under its own key (`<key>_ltstats`), so
        scores never see it; the climate card's gauge line uses it for days
        the raw record doesn't cover. Idempotent."""
        key = self.s.pairing.get("precipitation")
        spec = next((e for e in self.ha.entities if e.key == key), None)
        if spec is None or spec.kind != "rate":
            raise ValueError(f"the scored gauge {key!r} is not a rain-rate sensor; nothing to import")
        unit, stats = asyncio.run(hourly_statistics(self._base_url, self._token, spec.entity_id, start, end))
        out_key = gauge_history_key(key)
        rows = [(out_key, t + timedelta(hours=1), round(to_canonical("rain_rate", unit, v), 3), "mm", 1, True)
                for t, v in stats]
        return out_key, self.db.upsert_obs_hourly(rows)

    async def run_live(self, stop: asyncio.Event, initial_lookback: timedelta = timedelta(days=10)) -> None:
        """Live ingest forever. On every (re)connect: subscribe first, then
        backfill from the last known-good moment, so nothing falls in the
        seam. A rejected token stops the loop — it will not fix itself."""
        await asyncio.to_thread(self.register_series)
        margin = timedelta(minutes=self.ha.reconnect_backfill_margin_minutes)
        attempt = 0
        while not stop.is_set():
            buffer: list[ObsRow] = []
            state: dict = {}

            async def on_connected():
                nonlocal attempt
                now = utcnow()
                last = await asyncio.to_thread(self.db.last_covered_end, self.ha.source_name)
                b0, b1 = backfill_window(last, now, margin, initial_lookback)
                log.info("live connected; backfilling %s → %s", b0.isoformat(), b1.isoformat())
                await asyncio.to_thread(self.backfill, b0, b1)
                # Only now: a live interval recorded before a backfill that
                # fails would become the next "last covered" moment, and the
                # outage would never be fetched.
                state["cov"] = await asyncio.to_thread(self.db.add_coverage, self.ha.source_name, "live", now, now)
                attempt = 0
                self.on_status(True, f"connected; backfilled from {b0.isoformat()}")
                state["flusher"] = asyncio.create_task(self._flush_loop(buffer, state["cov"]))

            try:
                async for eid, ts, st in live_states(self._base_url, self._token, self.entity_ids, on_connected):
                    sid = self.series_ids.get(eid)
                    if sid is not None:
                        v, raw = parse_state(st)
                        buffer.append(ObsRow(sid, ts, v, raw))
                    if stop.is_set():
                        break
            except HATokenError:
                log.critical("Home Assistant token rejected; live ingest stopped")
                raise
            except Exception as e:  # VPN drop, HA restart, network
                log.warning("live connection lost: %s", e)
            finally:
                if "flusher" in state:
                    state["flusher"].cancel()
                if "cov" in state:
                    await asyncio.to_thread(self._flush, buffer, state["cov"])
            if not stop.is_set():
                attempt += 1
                await sleep_backoff(attempt)

    def _flush(self, buffer: list[ObsRow], coverage_id: int) -> None:
        rows = buffer[:]
        now = utcnow()
        self.db.insert_observations(rows)
        del buffer[: len(rows)]                  # stored; a failed insert keeps them for the next try
        # Coverage only advances to moments whose data is safely stored.
        self.db.extend_coverage(coverage_id, now)

    async def _flush_loop(self, buffer: list[ObsRow], coverage_id: int, every_s: float = 15) -> None:
        while True:
            await asyncio.sleep(every_s)
            try:
                await asyncio.to_thread(self._flush, buffer, coverage_id)
            except Exception as e:               # database restarting: the rows wait in the buffer
                log.warning("could not store %d live rows, will retry: %s", len(buffer), e)

    # -- derived ----------------------------------------------------------------

    def rollup(self, start: datetime, end: datetime) -> int:
        """Recompute obs_hourly for hours ending in (start, end]. Idempotent."""
        meta = self.db.series_meta(self.ha.source_name)
        if meta.empty:
            return 0
        hour_ends = pd.date_range(pd.Timestamp(start).ceil("h"), pd.Timestamp(end).floor("h"), freq="h", tz="UTC")
        if len(hour_ends) == 0:
            return 0
        coverage = self.db.coverage_intervals(self.ha.source_name, start - timedelta(hours=1), end)
        stale = self._stale_by_key(hour_ends[0] - pd.Timedelta(hours=1), end)
        n = 0
        for row in meta.itertuples():
            if row.kind == "event":
                continue
            obs = self.db.load_observations(self.ha.source_name, row.key, hour_ends[0] - pd.Timedelta(hours=1), end)
            gone = dropouts(obs, hour_ends[0] - pd.Timedelta(hours=1), end)
            obs = obs.dropna(subset=["value"]).copy() if not obs.empty else obs
            if not obs.empty:
                obs["value"] = [to_canonical(row.quantity, row.unit, v) for v in obs["value"]]
            tol = self.ha.reset_noise_tolerance.get(row.key, 0.0)
            if tol and row.unit:
                tol = to_canonical(row.quantity, row.unit, tol)
            hourly = hourly_rollup(obs, row.kind, hour_ends, coverage, tol)
            # Coverage is per source, not per sensor: before a new sensor's
            # first reading its hours are unobserved, not "covered, no rain".
            window = hour_ends[0] - pd.Timedelta(hours=1)
            first = self.db.first_observation(int(row.series_id)) or end
            if first > window:
                hourly = mask_stale(hourly, [(window.to_pydatetime(), first)])
            # Home Assistant answered but this sensor did not: neither dry nor
            # still raining at the last rate. Its hours are unobserved.
            hourly = mask_stale(hourly, gone)
            if stale.get(row.key):
                hourly = mask_stale(hourly, stale[row.key])
            unit = CANONICAL.get(row.quantity, "")
            n += self.db.upsert_obs_hourly(
                (row.key, r.hour_end.to_pydatetime(), r.value, unit, r.n_samples, bool(r.complete))
                for r in hourly.itertuples()
            )
        return n

    def _stale_by_key(self, start: datetime, end: datetime) -> dict[str, list[tuple[datetime, datetime]]]:
        """For each station with `alive_keys`: the spells in which it was
        frozen, applied to all of its keys (rain, wind and the alive keys)."""
        out: dict[str, list[tuple[datetime, datetime]]] = {}
        for st in self.s.stations:
            if not st.alive_keys:
                continue
            quiet = timedelta(minutes=st.stale_after_minutes)
            look_from = start - quiet
            samples = [self.db.load_observations(self.ha.source_name, k, look_from, end) for k in st.alive_keys]
            spells = stale_intervals(samples, look_from, end, quiet)
            spells = [(max(s, start), e) for s, e in spells if e > start]
            if not spells:
                continue
            log.info("%s: %d frozen spell(s) masked, e.g. %s to %s", st.name, len(spells), spells[0][0], spells[0][1])
            for k in {st.rain_key, st.wind_speed_key, st.wind_direction_key, *st.alive_keys} - {None}:
                out.setdefault(k, []).extend(spells)
        return out

    def catchment(self, days: int = 365) -> catch.Estimate:
        """Needs the HOUSE rain gauge and the cistern — never a nearby
        station, whose rain is not the rain on this roof."""
        missing = catchment_missing_keys(self.ha)
        if missing:
            return catch.Estimate(None, 0, None, None,
                                  f"skipped: needs {', '.join(missing)} in settings.yaml "
                                  "(house Tempest and cistern gauge)")
        end = utcnow()
        start = end - timedelta(days=days)
        meta = self.db.series_meta(self.ha.source_name).set_index("key")
        # Configured but never seen in HA (wrong ID, device adopted under
        # another name): say so loudly rather than quietly finding no storms.
        absent = [k for k in list(CATCHMENT_KEYS) + list(self.s.catchment.exclude_when_on)
                  if k in {e.key for e in self.ha.entities} and k not in meta.index]
        if absent:
            ids = {e.key: e.entity_id for e in self.ha.entities}
            log.error("catchment: configured entities have no data in HA: %s. Check the IDs with "
                      "`nevis check-entities`.", ", ".join(f"{k} ({ids[k]})" for k in absent))
            if any(k in CATCHMENT_KEYS for k in absent):
                return catch.Estimate(None, 0, None, None,
                                      "skipped: no data from " + ", ".join(ids[k] for k in absent if k in CATCHMENT_KEYS))

        def canon(key: str) -> pd.Series:
            df = self.db.load_observations(self.ha.source_name, key, start, end).dropna(subset=["value"])
            q, u = meta.loc[key, "quantity"], meta.loc[key, "unit"]
            return pd.Series([to_canonical(q, u, v) for v in df["value"]], index=df["ts"], dtype="float64")

        rain_mm = canon("rain_today")
        tol = self.ha.reset_noise_tolerance
        rain_in = increments(rain_mm, tol.get("rain_today", 0.0)).map(mm_to_in)
        caught = increments(canon("cistern_caught_today"), tol.get("cistern_caught_today", 0.0))
        volume = canon("cistern_volume")
        flags = {}
        for key in self.s.catchment.exclude_when_on:
            if key in meta.index:
                st = self.db.load_observations(self.ha.source_name, key, start, end)
                flags[key] = catch.on_intervals(st) if not st.empty else []
        events = catch.analyse_events(rain_in, caught, volume, self.s.catchment, now=pd.Timestamp(end), flags=flags)
        est = catch.estimate(events, self.s.catchment)
        if not events.empty:
            self.db.write_catchment(events, est.as_dict())
        return est
