"""Home Assistant access: REST for history backfill, WebSocket for live.

Failures are loud and specific. An expired token must never look like an
empty dataset.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import httpx
import websockets

from nevis_forecast.timeutil import ensure_utc, iso, parse_ts, utcnow

log = logging.getLogger(__name__)


class HAError(RuntimeError):
    pass


class HATokenError(HAError):
    """The token was rejected. Never retried silently."""

    def __init__(self, detail: str = ""):
        super().__init__(
            "Home Assistant rejected the access token"
            + (f" ({detail})" if detail else "")
            + ". The long-lived token in HA_TOKEN is expired, revoked, or for a "
            "different instance. Create a new one at Figtree HA → Profile → "
            "Security → Long-lived access tokens, update .env, and restart."
        )


class HAEntityMissing(HAError):
    pass


class HAClient:
    def __init__(self, base_url: str, token: str, *, max_skew_s: float = 60,
                 transport: httpx.BaseTransport | None = None, timeout: float = 30):
        self.base_url = base_url.rstrip("/")
        self._token = token
        self.max_skew_s = max_skew_s
        self.last_skew_s: float | None = None
        self._http = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    # -- REST -----------------------------------------------------------------

    def _get(self, path: str, params: dict | None = None) -> httpx.Response:
        try:
            r = self._http.get(path, params=params)
        except httpx.TransportError as e:
            raise HAError(f"cannot reach Home Assistant at {self.base_url}: {e}") from e
        if r.status_code == 401:
            raise HATokenError("HTTP 401")
        if r.status_code == 403:
            raise HATokenError("HTTP 403 — token lacks permission")
        self._check_skew(r)
        return r

    def _check_skew(self, r: httpx.Response) -> None:
        date = r.headers.get("date")
        if not date:
            return
        try:
            server = ensure_utc(parsedate_to_datetime(date))
        except (TypeError, ValueError):
            return
        skew = (utcnow() - server).total_seconds()
        self.last_skew_s = skew
        if abs(skew) > self.max_skew_s:
            log.warning(
                "clock skew between Beach and Figtree HA is %.0f s (limit %.0f s); "
                "timestamps are stored as HA reports them, in UTC", skew, self.max_skew_s,
            )

    def entity_state(self, entity_id: str) -> dict:
        r = self._get(f"/api/states/{entity_id}")
        if r.status_code == 404:
            raise HAEntityMissing(f"entity {entity_id} does not exist in Home Assistant at {self.base_url}")
        r.raise_for_status()
        return r.json()

    def unit_of(self, entity_id: str) -> str | None:
        return self.entity_state(entity_id).get("attributes", {}).get("unit_of_measurement")

    def history(self, entity_ids: Sequence[str], start: datetime, end: datetime) -> dict[str, list[tuple[datetime, str]]]:
        """All state changes for the entities in [start, end), as
        {entity_id: [(ts, state), ...]}. Includes the state at `start`."""
        params = {
            "filter_entity_id": ",".join(entity_ids),
            "end_time": iso(end),
            "minimal_response": "",
            "no_attributes": "",
            "significant_changes_only": "0",
        }
        r = self._get(f"/api/history/period/{iso(start)}", params)
        r.raise_for_status()
        return parse_history(r.json(), entity_ids)

    def history_chunked(self, entity_ids: Sequence[str], start: datetime, end: datetime,
                        chunk: timedelta) -> Iterator[tuple[datetime, datetime, dict]]:
        """Yield (chunk_start, chunk_end, history) across [start, end)."""
        t = start
        while t < end:
            t2 = min(t + chunk, end)
            yield t, t2, self.history(entity_ids, t, t2)
            t = t2


def parse_history(payload: list, entity_ids: Sequence[str]) -> dict[str, list[tuple[datetime, str]]]:
    """Parse /api/history/period with minimal_response. The first record of
    each entity carries entity_id; later ones only state + last_changed."""
    out: dict[str, list[tuple[datetime, str]]] = {e: [] for e in entity_ids}
    for series in payload:
        if not series:
            continue
        eid = series[0].get("entity_id")
        if eid is None:
            raise HAError("history response series has no entity_id in its first record")
        rows = out.setdefault(eid, [])
        for rec in series:
            ts = rec.get("last_changed") or rec.get("last_updated")
            if ts is None:
                continue
            rows.append((parse_ts(ts), rec.get("state")))
    return out


# -- WebSocket ----------------------------------------------------------------


def ws_url(base_url: str) -> str:
    if base_url.startswith("https://"):
        return "wss://" + base_url[len("https://"):] + "/api/websocket"
    if base_url.startswith("http://"):
        return "ws://" + base_url[len("http://"):] + "/api/websocket"
    raise ValueError(f"HA_URL must start with http:// or https://, got {base_url!r}")


async def live_states(base_url: str, token: str, entity_ids: Sequence[str],
                      on_connected=None) -> AsyncIterator[tuple[str, datetime, str]]:
    """Yield (entity_id, ts, state) for every change to the given entities.

    Uses a server-side `subscribe_trigger` on a state trigger, so only these
    entities cross the VPN — `subscribe_events` for state_changed would ship
    every state change in the house. Returns (raising) when the connection
    drops; the caller reconnects and backfills the gap.
    """
    async with websockets.connect(ws_url(base_url), max_size=8 * 2**20,
                                  ping_interval=30, ping_timeout=30) as ws:
        hello = json.loads(await ws.recv())
        if hello.get("type") != "auth_required":
            raise HAError(f"unexpected WebSocket greeting: {hello}")
        await ws.send(json.dumps({"type": "auth", "access_token": token}))
        auth = json.loads(await ws.recv())
        if auth.get("type") == "auth_invalid":
            raise HATokenError(auth.get("message", "auth_invalid"))
        if auth.get("type") != "auth_ok":
            raise HAError(f"unexpected auth reply: {auth}")
        await ws.send(json.dumps({
            "id": 1,
            "type": "subscribe_trigger",
            "trigger": {"platform": "state", "entity_id": list(entity_ids)},
        }))
        ack = json.loads(await ws.recv())
        if not ack.get("success"):
            raise HAError(f"subscribe_trigger failed: {ack.get('error')}")
        if on_connected is not None:
            await on_connected()
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") != "event":
                continue
            trig = msg.get("event", {}).get("variables", {}).get("trigger", {})
            to_state = trig.get("to_state")
            if not to_state:
                continue
            yield (
                to_state["entity_id"],
                parse_ts(to_state.get("last_changed") or to_state["last_updated"]),
                to_state.get("state"),
            )


async def hourly_statistics(base_url: str, token: str, statistic_id: str, start: datetime,
                            end: datetime) -> tuple[str | None, list[tuple[datetime, float]]]:
    """HA's long-term statistics for one sensor: (unit, [(hour start, mean)]).

    The recorder keeps hourly means of measurement sensors for good, unlike
    the ~10 days of raw history, so this reaches back to when the sensor was
    added. Only over the WebSocket API.
    """
    async with websockets.connect(ws_url(base_url), max_size=64 * 2**20) as ws:
        hello = json.loads(await ws.recv())
        if hello.get("type") != "auth_required":
            raise HAError(f"unexpected WebSocket greeting: {hello}")
        await ws.send(json.dumps({"type": "auth", "access_token": token}))
        auth = json.loads(await ws.recv())
        if auth.get("type") == "auth_invalid":
            raise HATokenError(auth.get("message", "auth_invalid"))
        if auth.get("type") != "auth_ok":
            raise HAError(f"unexpected auth reply: {auth}")

        async def call(i: int, msg: dict):
            await ws.send(json.dumps({"id": i, **msg}))
            while True:
                r = json.loads(await ws.recv())
                if r.get("id") == i:
                    if not r.get("success"):
                        raise HAError(f"{msg['type']} failed: {r.get('error')}")
                    return r.get("result")

        meta = await call(1, {"type": "recorder/get_statistics_metadata", "statistic_ids": [statistic_id]})
        unit = meta[0].get("statistics_unit_of_measurement") if meta else None
        res = await call(2, {"type": "recorder/statistics_during_period", "statistic_ids": [statistic_id],
                             "start_time": start.isoformat(), "end_time": end.isoformat(),
                             "period": "hour", "types": ["mean"]})
    rows = []
    for r in (res or {}).get(statistic_id, []):
        t, v = r.get("start"), r.get("mean")
        if v is None:
            continue
        ts = datetime.fromtimestamp(t / 1000, tz=timezone.utc) if isinstance(t, (int, float)) else parse_ts(t)
        rows.append((ts, float(v)))
    return unit, rows


async def sleep_backoff(attempt: int, cap: float = 300) -> None:
    await asyncio.sleep(min(cap, 2 ** min(attempt, 8)))
