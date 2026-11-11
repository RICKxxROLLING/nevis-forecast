import logging
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from nevis_forecast.obs.ha_client import HAClient, HAEntityMissing, HATokenError, parse_history, ws_url

T0 = datetime(2026, 11, 1, tzinfo=UTC)


def client(handler, **kw):
    return HAClient("http://ha.test:8123", "tok", transport=httpx.MockTransport(handler), **kw)


def test_expired_token_is_loud_not_empty():
    c = client(lambda req: httpx.Response(401, text="401: Unauthorized"))
    with pytest.raises(HATokenError, match="expired, revoked"):
        c.history(["sensor.x"], T0, T0 + timedelta(hours=1))


def test_missing_entity():
    c = client(lambda req: httpx.Response(404, json={"message": "Entity not found."}))
    with pytest.raises(HAEntityMissing):
        c.unit_of("sensor.nope")


def test_unreachable_is_specific():
    def boom(req):
        raise httpx.ConnectError("no route to host")
    from nevis_forecast.obs.ha_client import HAError
    with pytest.raises(HAError, match="cannot reach"):
        client(boom).history(["sensor.x"], T0, T0)


def test_history_request_and_parse():
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        seen["auth"] = req.headers["authorization"]
        return httpx.Response(200, json=[[
            {"entity_id": "sensor.rain", "state": "0.0", "last_changed": "2026-11-01T00:00:00+00:00"},
            {"state": "0.12", "last_changed": "2026-11-01T00:30:00.123+00:00"},
            {"state": "unavailable", "last_changed": "2026-11-01T00:40:00Z"},
        ]])

    out = client(handler).history(["sensor.rain"], T0, T0 + timedelta(hours=1))
    assert "/api/history/period/2026-11-01T00:00:00+00:00" in seen["url"]
    assert "significant_changes_only=0" in seen["url"]
    assert seen["auth"] == "Bearer tok"
    rows = out["sensor.rain"]
    assert [s for _, s in rows] == ["0.0", "0.12", "unavailable"]
    assert all(t.tzinfo is not None for t, _ in rows)


def test_parse_history_keeps_requested_empty():
    assert parse_history([], ["sensor.a"]) == {"sensor.a": []}


def test_clock_skew_warns(caplog):
    skewed = datetime.now(UTC) - timedelta(minutes=10)
    c = client(lambda r: httpx.Response(200, json=[], headers={"date": format_datetime(skewed, usegmt=True)}),
               max_skew_s=60)
    with caplog.at_level(logging.WARNING):
        c.history(["sensor.a"], T0, T0)
    assert c.last_skew_s == pytest.approx(600, abs=5)
    assert "clock skew" in caplog.text


def test_ws_url():
    assert ws_url("https://x:8123") == "wss://x:8123/api/websocket"
    assert ws_url("http://x") == "ws://x/api/websocket"
