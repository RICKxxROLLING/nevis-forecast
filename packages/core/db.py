"""TimescaleDB access. Plain SQL, synchronous psycopg; async callers use
asyncio.to_thread. Every insert is idempotent so backfills can be re-run."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from importlib.resources import files

import pandas as pd
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .config import EntitySpec


def schema_sql() -> str:
    return files("nevis_forecast").joinpath("schema.sql").read_text(encoding="utf-8")


@dataclass(frozen=True)
class ObsRow:
    series_id: int
    ts: datetime
    value: float | None
    state: str | None


class Database:
    def __init__(self, dsn: str):
        self._dsn = dsn

    @contextmanager
    def conn(self):
        with psycopg.connect(self._dsn, autocommit=False) as c:
            with c.cursor() as cur:
                cur.execute("SET TIME ZONE 'UTC'")
            yield c

    # -- schema ---------------------------------------------------------------

    def ensure_database(self) -> bool:
        """Create this DSN's database if it does not exist yet (a second site
        sharing the TimescaleDB container). True if it was created."""
        try:
            with psycopg.connect(self._dsn):
                return False
        except psycopg.OperationalError as e:
            if "does not exist" not in str(e):
                raise
        from psycopg.conninfo import conninfo_to_dict, make_conninfo

        info = conninfo_to_dict(self._dsn)
        name = info.get("dbname")
        admin = make_conninfo(**{**info, "dbname": "postgres"})
        with psycopg.connect(admin, autocommit=True) as c:
            c.execute(f'CREATE DATABASE "{name}"')
        return True

    def init_schema(self) -> None:
        with self.conn() as c:
            c.execute(schema_sql())
            c.commit()

    def ensure_readonly_role(self, role: str, password: str) -> None:
        """A login that can only read, for the web container. Idempotent;
        re-run after every schema change so new tables are covered.
        Needs the database owner (the compose POSTGRES_USER is)."""
        from psycopg import sql

        with self.conn() as c:
            exists = c.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone()
            verb = "ALTER" if exists else "CREATE"
            c.execute(sql.SQL(verb + " ROLE {} LOGIN PASSWORD {}").format(sql.Identifier(role), sql.Literal(password)))
            dbname = c.execute("SELECT current_database()").fetchone()[0]
            for stmt in (
                "ALTER ROLE {r} SET default_transaction_read_only = on",
                "GRANT CONNECT ON DATABASE {d} TO {r}",
                "GRANT USAGE ON SCHEMA public TO {r}",
                "GRANT SELECT ON ALL TABLES IN SCHEMA public TO {r}",
                "ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO {r}",
                "REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON ALL TABLES IN SCHEMA public FROM {r}",
            ):
                c.execute(sql.SQL(stmt).format(r=sql.Identifier(role), d=sql.Identifier(dbname)))
            c.commit()

    def sync_pairing(self, pairing: dict[str, str]) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM variable_pairing")
            with c.cursor() as cur:
                cur.executemany(
                    "INSERT INTO variable_pairing (variable, obs_key) VALUES (%s, %s)",
                    list(pairing.items()),
                )
            c.commit()

    # -- observations ---------------------------------------------------------

    def upsert_series(self, source: str, spec: EntitySpec, unit: str | None) -> int:
        with self.conn() as c:
            clash = c.execute(
                "SELECT entity_id FROM obs_series WHERE source = %s AND key = %s AND entity_id <> %s",
                (source, spec.key, spec.entity_id),
            ).fetchone()
            if clash:
                raise ValueError(
                    f"key {spec.key!r} already holds data from {clash[0]}; pointing it at "
                    f"{spec.entity_id} would mix two sensors in one series. Use a new key."
                )
            row = c.execute(
                """
                INSERT INTO obs_series (source, key, entity_id, kind, quantity, unit)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (source, entity_id) DO UPDATE
                    SET key = EXCLUDED.key, kind = EXCLUDED.kind,
                        quantity = EXCLUDED.quantity,
                        unit = COALESCE(EXCLUDED.unit, obs_series.unit)
                RETURNING series_id
                """,
                (source, spec.key, spec.entity_id, spec.kind, spec.quantity, unit),
            ).fetchone()
            c.commit()
            return row[0]

    def insert_observations(self, rows: Sequence[ObsRow]) -> int:
        """Insert; existing (series_id, ts) rows are left untouched. Returns
        how many were new."""
        if not rows:
            return 0
        with self.conn() as c:
            with c.cursor() as cur:
                cur.execute(
                    "CREATE TEMP TABLE _obs (LIKE observation INCLUDING DEFAULTS) ON COMMIT DROP"
                )
                with cur.copy("COPY _obs (series_id, ts, value, state) FROM STDIN") as cp:
                    for r in rows:
                        cp.write_row((r.series_id, r.ts, r.value, r.state))
                cur.execute(
                    """
                    INSERT INTO observation (series_id, ts, value, state)
                    SELECT DISTINCT ON (series_id, ts) series_id, ts, value, state FROM _obs
                    ON CONFLICT (series_id, ts) DO NOTHING
                    """
                )
                n = cur.rowcount
            c.commit()
            return n

    def add_coverage(self, source: str, method: str, start: datetime, end: datetime) -> int:
        with self.conn() as c:
            row = c.execute(
                "INSERT INTO ingest_coverage (source, method, start_ts, end_ts) "
                "VALUES (%s, %s, %s, %s) RETURNING coverage_id",
                (source, method, start, end),
            ).fetchone()
            c.commit()
            return row[0]

    def extend_coverage(self, coverage_id: int, end: datetime) -> None:
        with self.conn() as c:
            c.execute(
                "UPDATE ingest_coverage SET end_ts = GREATEST(end_ts, %s) WHERE coverage_id = %s",
                (end, coverage_id),
            )
            c.commit()

    def coverage_intervals(self, source: str, start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
        with self.conn() as c:
            return [
                (r[0], r[1])
                for r in c.execute(
                    "SELECT start_ts, end_ts FROM ingest_coverage "
                    "WHERE source = %s AND end_ts > %s AND start_ts < %s ORDER BY start_ts",
                    (source, start, end),
                )
            ]

    def last_covered_end(self, source: str) -> datetime | None:
        with self.conn() as c:
            row = c.execute(
                "SELECT max(end_ts) FROM ingest_coverage WHERE source = %s", (source,)
            ).fetchone()
            return row[0]

    def series_meta(self, source: str) -> pd.DataFrame:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM obs_series WHERE source = %s", (source,))
            meta = pd.DataFrame(cur.fetchall())
        if not meta.empty:
            # A sensor without a unit (a count) must read back as None: pandas
            # can turn it into NaN, which the unit conversions choke on.
            meta["unit"] = meta["unit"].astype(object).where(meta["unit"].notna(), None)
        return meta

    def first_observation(self, series_id: int) -> datetime | None:
        """When this series' first reading was stored; None if it has none."""
        with self.conn() as c:
            return c.execute("SELECT min(ts) FROM observation WHERE series_id = %s", (series_id,)).fetchone()[0]

    def load_observations(self, source: str, key: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Rows in [start, end) plus the last row before start, so cumulative
        and instant series have a baseline at the window edge. When that row
        is not a number (the sensor was unavailable), the last reading before
        it comes too: without it, rain that a daily total catches up with
        after a dropout would have nothing to be measured from."""
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                WITH s AS (SELECT series_id FROM obs_series WHERE source = %(src)s AND key = %(key)s)
                (SELECT o.ts, o.value, o.state FROM observation o JOIN s USING (series_id)
                  WHERE o.ts < %(start)s ORDER BY o.ts DESC LIMIT 1)
                UNION
                (SELECT o.ts, o.value, o.state FROM observation o JOIN s USING (series_id)
                  WHERE o.ts < %(start)s AND o.value IS NOT NULL ORDER BY o.ts DESC LIMIT 1)
                UNION ALL
                (SELECT o.ts, o.value, o.state FROM observation o JOIN s USING (series_id)
                  WHERE o.ts >= %(start)s AND o.ts < %(end)s)
                ORDER BY ts
                """,
                {"src": source, "key": key, "start": start, "end": end},
            )
            df = pd.DataFrame(cur.fetchall(), columns=["ts", "value", "state"])
        if not df.empty:
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            df["value"] = df["value"].astype("float64")
        return df

    def upsert_obs_hourly(self, rows: Iterable[tuple]) -> int:
        """rows: (key, hour_end, value, unit, n_samples, complete). Recomputed
        hours replace earlier values — late-arriving backfill improves them."""
        rows = list(rows)
        if not rows:
            return 0
        with self.conn() as c:
            with c.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO obs_hourly (key, hour_end, value, unit, n_samples, complete)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (key, hour_end) DO UPDATE SET
                        value = EXCLUDED.value, unit = EXCLUDED.unit,
                        n_samples = EXCLUDED.n_samples, complete = EXCLUDED.complete,
                        computed_at = now()
                    """,
                    rows,
                )
            c.commit()
        return len(rows)

    def load_obs_hourly(self, key: str, start: datetime, end: datetime, raw: bool = False) -> pd.DataFrame:
        """Hourly observations. An hour with a data-quality flag comes back
        with complete = False (and its checks in `qc`), so every scorer and
        learner skips it; raw=True ignores the flags (the quality job)."""
        if raw:
            sql = ("SELECT hour_end, value, complete, NULL::text AS qc FROM obs_hourly "
                   "WHERE key = %(key)s AND hour_end > %(start)s AND hour_end <= %(end)s ORDER BY hour_end")
        else:
            sql = """
                SELECT o.hour_end, o.value, o.complete AND f.qc IS NULL AS complete, f.qc
                FROM obs_hourly o
                LEFT JOIN (SELECT hour_end, string_agg(flag, ',' ORDER BY flag) AS qc FROM obs_qc_flag
                           WHERE key = %(key)s AND hour_end > %(start)s AND hour_end <= %(end)s
                           GROUP BY hour_end) f USING (hour_end)
                WHERE o.key = %(key)s AND o.hour_end > %(start)s AND o.hour_end <= %(end)s
                ORDER BY o.hour_end
            """
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, {"key": key, "start": start, "end": end})
            df = pd.DataFrame(cur.fetchall(), columns=["hour_end", "value", "complete", "qc"])
        if not df.empty:
            df["hour_end"] = pd.to_datetime(df["hour_end"], utc=True)
        return df

    def replace_qc_flags(self, start: datetime, end: datetime, rows: Iterable[tuple]) -> int:
        """rows: (key, hour_end, flag, detail). Replaces every flag on hours
        ending in (start, end]."""
        rows = list(rows)
        with self.conn() as c:
            c.execute("DELETE FROM obs_qc_flag WHERE hour_end > %s AND hour_end <= %s", (start, end))
            if rows:
                with c.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO obs_qc_flag (key, hour_end, flag, detail) VALUES (%s, %s, %s, %s) "
                        "ON CONFLICT (key, hour_end, flag) DO UPDATE SET detail = EXCLUDED.detail, computed_at = now()",
                        rows,
                    )
            c.commit()
        return len(rows)

    def load_qc_flags(self, start: datetime, end: datetime) -> pd.DataFrame:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT key, hour_end, flag, detail FROM obs_qc_flag "
                "WHERE hour_end > %s AND hour_end <= %s ORDER BY key, hour_end",
                (start, end),
            )
            df = pd.DataFrame(cur.fetchall(), columns=["key", "hour_end", "flag", "detail"])
        if not df.empty:
            df["hour_end"] = pd.to_datetime(df["hour_end"], utc=True)
        return df

    # -- forecasts ------------------------------------------------------------

    def insert_forecast_run(self, run: dict, values: Sequence[tuple[str, datetime, float | None]]) -> int | None:
        """Store one fetch. Returns run_id, or None if this exact fetch was
        already stored (idempotent re-runs)."""
        with self.conn() as c:
            row = c.execute(
                """
                INSERT INTO forecast_run (provider, model, latitude, longitude, fetched_at,
                    model_init_time, grid_latitude, grid_longitude, grid_elevation,
                    response_sha256, raw_gz)
                VALUES (%(provider)s, %(model)s, %(latitude)s, %(longitude)s, %(fetched_at)s,
                    %(model_init_time)s, %(grid_latitude)s, %(grid_longitude)s,
                    %(grid_elevation)s, %(response_sha256)s, %(raw_gz)s)
                ON CONFLICT (provider, model, latitude, longitude, fetched_at) DO NOTHING
                RETURNING run_id
                """,
                run,
            ).fetchone()
            if row is None:
                c.rollback()
                return None
            run_id = row[0]
            with c.cursor() as cur:
                with cur.copy("COPY forecast_value (run_id, variable, valid_time, value) FROM STDIN") as cp:
                    for var, vt, val in values:
                        cp.write_row((run_id, var, vt, val))
            c.commit()
            return run_id

    def load_forecast_values(self, model: str, variable: str, start: datetime, end: datetime) -> pd.DataFrame:
        """All values for runs fetched in [start - 4 days, end), for baseline
        reconstruction."""
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT r.fetched_at, v.valid_time, v.value
                FROM forecast_value v JOIN forecast_run r USING (run_id)
                WHERE r.model = %s AND v.variable = %s
                  AND r.fetched_at >= %s::timestamptz - INTERVAL '4 days' AND r.fetched_at < %s
                ORDER BY r.fetched_at, v.valid_time
                """,
                (model, variable, start, end),
            )
            df = pd.DataFrame(cur.fetchall(), columns=["fetched_at", "valid_time", "value"])
        if not df.empty:
            df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True)
            df["valid_time"] = pd.to_datetime(df["valid_time"], utc=True)
        return df

    def load_forecast_values_near(self, model: str, variable: str, start: datetime, end: datetime,
                                  hour_utc: int, lookback_h: int = 7) -> pd.DataFrame:
        """Like load_forecast_values, but only runs fetched in the
        `lookback_h` hours up to `hour_utc` each day, and only the values a
        24 h window after that hour can use. Months of history stay cheap."""
        with self.conn() as c, c.cursor() as cur:
            cur.execute(
                """
                SELECT r.fetched_at, v.valid_time, v.value
                FROM forecast_run r JOIN forecast_value v USING (run_id)
                WHERE r.model = %s AND v.variable = %s AND r.fetched_at >= %s AND r.fetched_at < %s
                  AND ((%s - EXTRACT(HOUR FROM r.fetched_at)::int + 24) %% 24) < %s
                  AND v.valid_time <= r.fetched_at + make_interval(hours => %s)
                ORDER BY r.fetched_at, v.valid_time
                """,
                (model, variable, start, end, hour_utc, lookback_h, lookback_h + 25),
            )
            df = pd.DataFrame(cur.fetchall(), columns=["fetched_at", "valid_time", "value"])
        if not df.empty:
            df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True)
            df["valid_time"] = pd.to_datetime(df["valid_time"], utc=True)
        return df

    def has_run(self, model: str, init_time: datetime) -> bool:
        with self.conn() as c:
            return c.execute("SELECT 1 FROM forecast_run WHERE model = %s AND model_init_time = %s LIMIT 1",
                             (model, init_time)).fetchone() is not None

    def latest_runs(self, models: Sequence[str]) -> list[dict]:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT DISTINCT ON (model) run_id, model, fetched_at, model_init_time, grid_elevation
                FROM forecast_run WHERE model = ANY(%s)
                ORDER BY model, fetched_at DESC
                """,
                (list(models),),
            )
            return cur.fetchall()

    def run_values(self, run_ids: Sequence[int], variables: Sequence[str]) -> pd.DataFrame:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT run_id, variable, valid_time, value FROM forecast_value "
                "WHERE run_id = ANY(%s) AND variable = ANY(%s) ORDER BY valid_time",
                (list(run_ids), list(variables)),
            )
            df = pd.DataFrame(cur.fetchall(), columns=["run_id", "variable", "valid_time", "value"])
        if not df.empty:
            df["valid_time"] = pd.to_datetime(df["valid_time"], utc=True)
        return df

    def dayahead_forecasts(self, variable: str, start: datetime, end: datetime, min_lead_h: float) -> pd.DataFrame:
        """For each model and hour in (start, end]: the value from the most
        recent run issued at least `min_lead_h` before that hour."""
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT DISTINCT ON (r.model, v.valid_time) r.model, v.valid_time, v.value, r.fetched_at
                FROM forecast_value v JOIN forecast_run r USING (run_id)
                WHERE v.variable = %s AND v.valid_time > %s AND v.valid_time <= %s
                  AND v.valid_time - r.fetched_at >= make_interval(hours => %s)
                ORDER BY r.model, v.valid_time, r.fetched_at DESC
                """,
                (variable, start, end, int(min_lead_h)),
            )
            df = pd.DataFrame(cur.fetchall(), columns=["model", "valid_time", "value", "fetched_at"])
        if not df.empty:
            df["valid_time"] = pd.to_datetime(df["valid_time"], utc=True)
        return df

    def run_window_totals(self, models: Sequence[str], variable: str, start: datetime, end: datetime,
                          issued_since: datetime) -> pd.DataFrame:
        """For every run of each model fetched in [issued_since, end]: its total
        of `variable` over valid times (start, end], and how many hours it
        covered. Run-to-run convergence is built from this."""
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT r.model, r.fetched_at, r.model_init_time, sum(v.value) AS total, count(v.value) AS hours
                FROM forecast_run r JOIN forecast_value v USING (run_id)
                WHERE r.model = ANY(%s) AND r.fetched_at >= %s AND r.fetched_at <= %s
                  AND v.variable = %s AND v.valid_time > %s AND v.valid_time <= %s
                GROUP BY r.run_id, r.model, r.fetched_at, r.model_init_time
                ORDER BY r.model, r.fetched_at
                """,
                (list(models), issued_since, end, variable, start, end),
            )
            df = pd.DataFrame(cur.fetchall(), columns=["model", "fetched_at", "model_init_time", "total", "hours"])
        if not df.empty:
            df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True)
        return df

    def ping(self) -> bool:
        with self.conn() as c:
            return c.execute("SELECT 1").fetchone()[0] == 1

    def latest_catchment(self) -> dict | None:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM catchment_estimate ORDER BY computed_at DESC LIMIT 1")
            return cur.fetchone()

    # -- Phase 1: GOES frames and nowcasts -------------------------------------

    def insert_goes_frame(self, row: dict) -> None:
        cols = list(row)
        with self.conn() as c:
            c.execute(
                f"INSERT INTO goes_frame ({', '.join(cols)}) VALUES ({', '.join('%s' for _ in cols)}) "
                "ON CONFLICT (scan_start) DO NOTHING",
                [row[k] for k in cols],
            )
            c.commit()

    def known_scans(self, since: datetime, band: int | None = None) -> set[datetime]:
        with self.conn() as c:
            if band is None:
                rows = c.execute("SELECT scan_start FROM goes_frame WHERE scan_start >= %s", (since,)).fetchall()
            else:
                rows = c.execute("SELECT scan_start FROM goes_frame WHERE scan_start >= %s AND band = %s",
                                 (since, band)).fetchall()
        return {r[0] for r in rows}

    def goes_frame_stats(self, since: datetime, band: int = 13) -> dict:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT count(*) AS frames, avg(bytes_read) AS mean_bytes, max(bytes_read) AS max_bytes, "
                "sum(bytes_read) AS total_bytes, max(frame_time) AS newest FROM goes_frame "
                "WHERE scan_start >= %s AND band = %s",
                (since, band),
            )
            return cur.fetchone()

    def insert_nowcast(self, run: dict, points: dict[str, tuple]) -> int | None:
        """`points`: name → (valid_end list, members × steps list[, satellite-only members])."""
        cols = list(run)
        with self.conn() as c:
            row = c.execute(
                f"INSERT INTO nowcast_run ({', '.join(cols)}) VALUES ({', '.join('%s' for _ in cols)}) "
                "ON CONFLICT (issued_at) DO NOTHING RETURNING run_id",
                [Jsonb(run[k]) if k in ("motion", "layers") and run[k] is not None else run[k] for k in cols],
            ).fetchone()
            if row is None:
                c.rollback()
                return None
            with c.cursor() as cur:
                cur.executemany(
                    "INSERT INTO nowcast_point (run_id, point, valid_end, member_mm, sat_member_mm) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    [(row[0], name, v[0], v[1], v[2] if len(v) > 2 else None) for name, v in points.items()],
                )
            c.commit()
            return row[0]

    def latest_nowcast(self) -> dict | None:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM nowcast_run ORDER BY issued_at DESC LIMIT 1")
            return cur.fetchone()

    def nowcast_points(self, point: str, start: datetime, end: datetime, statuses=("ok", "dry")) -> pd.DataFrame:
        """Runs issued in [start, end] with their ensemble for `point`."""
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT r.run_id, r.issued_at, r.frame_time, r.status, r.method, r.step_minutes,
                       p.valid_end, p.member_mm, p.sat_member_mm
                FROM nowcast_run r JOIN nowcast_point p USING (run_id)
                WHERE p.point = %s AND r.issued_at >= %s AND r.issued_at <= %s AND r.status = ANY(%s)
                ORDER BY r.issued_at
                """,
                (point, start, end, list(statuses)),
            )
            df = pd.DataFrame(cur.fetchall(), columns=["run_id", "issued_at", "frame_time", "status", "method",
                                                       "step_minutes", "valid_end", "member_mm", "sat_member_mm"])
        if not df.empty:
            df["issued_at"] = pd.to_datetime(df["issued_at"], utc=True)
        return df

    def nowcast_history(self, start: datetime, end: datetime) -> pd.DataFrame:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT issued_at, frame_time, status, method FROM nowcast_run "
                "WHERE issued_at >= %s AND issued_at <= %s ORDER BY issued_at",
                (start, end),
            )
            return pd.DataFrame(cur.fetchall(), columns=["issued_at", "frame_time", "status", "method"])

    # -- MOS ------------------------------------------------------------------

    def insert_mos_model(self, row: dict) -> None:
        cols = list(row)
        with self.conn() as c:
            c.execute(f"INSERT INTO mos_model ({', '.join(cols)}) VALUES ({', '.join('%s' for _ in cols)}) "
                      "ON CONFLICT (version) DO NOTHING",
                      [Jsonb(row[k]) if k == "metrics" and row[k] is not None else row[k] for k in cols])
            c.commit()

    def active_mos_model(self) -> dict | None:
        """The newest promoted model."""
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM mos_model WHERE promoted ORDER BY trained_at DESC LIMIT 1")
            return cur.fetchone()

    def latest_mos_attempt(self) -> dict | None:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM mos_model ORDER BY trained_at DESC LIMIT 1")
            return cur.fetchone()

    # -- rain soon ------------------------------------------------------------

    def insert_soon(self, row: dict) -> None:
        cols = list(row)
        with self.conn() as c:
            c.execute(f"INSERT INTO soon_check ({', '.join(cols)}) VALUES ({', '.join('%s' for _ in cols)}) "
                      "ON CONFLICT (issued_at) DO NOTHING",
                      [Jsonb(row[k]) if k == "layers" and row[k] is not None else row[k] for k in cols])
            c.commit()

    def load_soon(self, start: datetime, end: datetime) -> pd.DataFrame:
        cols = ["issued_at", "status", "prob", "minutes_until", "raining_now", "alert"]
        with self.conn() as c, c.cursor() as cur:
            cur.execute(f"SELECT {', '.join(cols)} FROM soon_check WHERE issued_at >= %s AND issued_at <= %s "
                        "ORDER BY issued_at", (start, end))
            df = pd.DataFrame(cur.fetchall(), columns=cols)
        if not df.empty:
            df["issued_at"] = pd.to_datetime(df["issued_at"], utc=True)
        return df

    def latest_soon(self) -> dict | None:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM soon_check ORDER BY issued_at DESC LIMIT 1")
            return cur.fetchone()

    # -- Phase 3 trial: WRF 1 km map ------------------------------------------

    def insert_wrf_field(self, row: dict) -> None:
        """One cycle's map; a re-run of the same cycle replaces it."""
        cols = list(row)
        with self.conn() as c:
            c.execute(
                f"INSERT INTO wrf_field ({', '.join(cols)}) VALUES ({', '.join('%s' for _ in cols)}) "
                f"ON CONFLICT (cycle) DO UPDATE SET {', '.join(f'{k} = EXCLUDED.{k}' for k in cols if k != 'cycle')}",
                [Jsonb(row[k]) if k in ("bounds", "detail") and row[k] is not None else row[k] for k in cols],
            )
            c.commit()

    def insert_wrf_verify_field(self, row: dict) -> None:
        """A downscale grid's map (verification only); a re-run replaces it."""
        cols = list(row)
        with self.conn() as c:
            c.execute(
                f"INSERT INTO wrf_verify_field ({', '.join(cols)}) VALUES ({', '.join('%s' for _ in cols)}) "
                f"ON CONFLICT (cycle, model) DO UPDATE SET "
                f"{', '.join(f'{k} = EXCLUDED.{k}' for k in cols if k not in ('cycle', 'model'))}",
                [Jsonb(row[k]) if k in ("bounds", "detail") and row[k] is not None else row[k] for k in cols],
            )
            c.commit()

    def wrf_fields_since(self, since: datetime) -> list[dict]:
        """PEAK's maps for cycles from `since` (1 km verification)."""
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM wrf_field WHERE cycle >= %s ORDER BY cycle", (since,))
            return cur.fetchall()

    def wrf_verify_fields_since(self, since: datetime) -> list[dict]:
        """Downscale maps (Guadeloupe 1 km and its 3 km) from `since`."""
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM wrf_verify_field WHERE cycle >= %s ORDER BY cycle, model", (since,))
            return cur.fetchall()

    def wrf_map(self, table: str, model: str, cycle: datetime) -> dict | None:
        if table not in ("wrf_field", "wrf_verify_field"):
            raise ValueError(table)
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute(f"SELECT * FROM {table} WHERE model = %s AND cycle = %s", (model, cycle))
            return cur.fetchone()

    def latest_wrf_field(self) -> dict | None:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM wrf_field ORDER BY cycle DESC LIMIT 1")
            return cur.fetchone()

    def wrf_fields(self, n: int) -> list[dict]:
        """The newest `n` runs' maps, newest first (the lagged ensemble)."""
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM wrf_field ORDER BY cycle DESC LIMIT %s", (n,))
            return cur.fetchall()

    # -- calibration ----------------------------------------------------------

    def insert_calibration(self, row: dict) -> None:
        cols = list(row)
        with self.conn() as c:
            c.execute(f"INSERT INTO calibration_fit ({', '.join(cols)}) VALUES ({', '.join('%s' for _ in cols)})",
                      [Jsonb(row[k]) if k in ("params", "detail") and row[k] is not None else row[k] for k in cols])
            c.commit()

    def latest_calibrations(self) -> list[dict]:
        with self.conn() as c, c.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT DISTINCT ON (window_h) * FROM calibration_fit ORDER BY window_h, fitted_at DESC")
            return cur.fetchall()

    # -- climate --------------------------------------------------------------

    def climate_last_day(self, source: str):
        with self.conn() as c:
            return c.execute("SELECT max(day) FROM climate_daily WHERE source = %s", (source,)).fetchone()[0]

    def upsert_climate_daily(self, source: str, rows) -> int:
        rows = [(source, d, float(v)) for d, v in rows if v is not None]
        if not rows:
            return 0
        with self.conn() as c:
            with c.cursor() as cur:
                cur.executemany(
                    "INSERT INTO climate_daily (source, day, precip_mm) VALUES (%s, %s, %s) "
                    "ON CONFLICT (source, day) DO UPDATE SET precip_mm = EXCLUDED.precip_mm, fetched_at = now()",
                    rows,
                )
            c.commit()
        return len(rows)

    def replace_climate_daily(self, source: str, rows) -> int:
        """Replace every row of `source` (for the provisional gap fill)."""
        with self.conn() as c:
            c.execute("DELETE FROM climate_daily WHERE source = %s", (source,))
            c.commit()
        return self.upsert_climate_daily(source, rows)

    def load_climate_daily(self, source: str) -> pd.Series:
        with self.conn() as c:
            rows = c.execute("SELECT day, precip_mm FROM climate_daily WHERE source = %s ORDER BY day",
                             (source,)).fetchall()
        return pd.Series([r[1] for r in rows], index=[r[0] for r in rows], dtype="float64")

    def upsert_climate_index(self, name: str, rows) -> int:
        """`rows`: (season, year, value)."""
        rows = [(name, int(y), s, float(v)) for s, y, v in rows]
        if not rows:
            return 0
        with self.conn() as c:
            with c.cursor() as cur:
                cur.executemany(
                    "INSERT INTO climate_index (name, year, season, value) VALUES (%s, %s, %s, %s) "
                    "ON CONFLICT (name, year, season) DO UPDATE SET value = EXCLUDED.value, fetched_at = now()",
                    rows,
                )
            c.commit()
        return len(rows)

    def load_climate_index(self, name: str) -> pd.DataFrame:
        order = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
        with self.conn() as c:
            rows = c.execute("SELECT season, year, value FROM climate_index WHERE name = %s", (name,)).fetchall()
        df = pd.DataFrame(rows, columns=["season", "year", "anom"])
        if not df.empty:
            df["k"] = df["season"].map({s: i for i, s in enumerate(order)})
            df = df.sort_values(["year", "k"]).drop(columns="k").reset_index(drop=True)
        return df

    # -- catchment ------------------------------------------------------------

    def write_catchment(self, events: pd.DataFrame, estimate: dict) -> None:
        with self.conn() as c:
            with c.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO catchment_event (event_start, event_end, rain_in, caught_gal,
                        ratio_gal_per_in, excluded, exclude_reason)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (event_start) DO UPDATE SET
                        event_end = EXCLUDED.event_end, rain_in = EXCLUDED.rain_in,
                        caught_gal = EXCLUDED.caught_gal,
                        ratio_gal_per_in = EXCLUDED.ratio_gal_per_in,
                        excluded = EXCLUDED.excluded, exclude_reason = EXCLUDED.exclude_reason,
                        computed_at = now()
                    """,
                    [
                        (r.start, r.end, r.rain_in, r.caught_gal, r.ratio, r.excluded, r.exclude_reason)
                        for r in events.itertuples()
                    ],
                )
                cur.execute(
                    """
                    INSERT INTO catchment_estimate (computed_at, rolling_median_gal_per_in, n_events,
                        regression_slope_gal_per_in, regression_intercept_gal, method)
                    VALUES (now(), %(rolling_median)s, %(n_events)s, %(slope)s, %(intercept)s, %(method)s)
                    """,
                    estimate,
                )
            c.commit()
