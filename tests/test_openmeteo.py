import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from nevis_forecast.config import load_settings
from nevis_forecast.obs import openmeteo

S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")
T = [1762041600, 1762045200]  # 2025-11-02 00:00, 01:00 UTC


def payload(suffix=""):
    return {"latitude": 17.125, "longitude": -62.625, "elevation": 120.0,
            "hourly": {"time": T, f"precipitation{suffix}": [0.0, 1.2], f"temperature_2m{suffix}": [26.1, None]}}


def test_parse_bare_and_suffixed():
    for sfx in ("", "_gfs_seamless"):
        vals = openmeteo.parse_response(payload(sfx), "gfs_seamless")
        assert ("precipitation", datetime.fromtimestamp(T[1], UTC), 1.2) in vals
        assert ("temperature_2m", datetime.fromtimestamp(T[1], UTC), None) in vals


def test_request_is_single_model_metric():
    p = openmeteo.request_params(S.open_meteo, S.site, "ecmwf_ifs025")
    assert p["models"] == "ecmwf_ifs025"
    assert p["wind_speed_unit"] == "ms" and p["timezone"] == "GMT"


def test_one_model_failing_does_not_stop_others():
    def handler(req):
        if req.url.path.endswith("meta.json"):
            return httpx.Response(200, json={"last_run_initialisation_time": 1762041600})
        model = req.url.params["models"]
        if model == "icon_seamless":
            return httpx.Response(400, json={"error": True, "reason": "Cannot initialize model"})
        return httpx.Response(200, content=json.dumps(payload()).encode())

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        runs, failures = openmeteo.fetch_all(c, S.open_meteo, S.site)
    assert set(failures) == {"icon_seamless"}
    assert len(runs) == len(S.open_meteo.models) - 1
    r = runs[0].run
    assert r["grid_latitude"] == 17.125 and r["model_init_time"] is not None
    assert len({x.run["fetched_at"] for x in runs}) == 1  # one issue time per round
    assert r["raw_gz"] and len(r["response_sha256"]) == 64


def test_error_payload_raises():
    with pytest.raises(ValueError):
        openmeteo.parse_response({"error": True, "reason": "bad"}, "m")
