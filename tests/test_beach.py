"""The second site (Beach): its settings, the rain-rate gauge, and that the
Nevis site is unchanged by making things per-site."""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml

from nevis_forecast.config import load_settings
from nevis_forecast.obs.series import hourly_rollup
from nevis_forecast.publish.mqtt import build_state, discovery_payloads
from nevis_forecast.units import to_canonical

ROOT = Path(__file__).resolve().parents[1]
BEACH = load_settings(ROOT / "config" / "beach" / "settings.yaml")
NEVIS = load_settings(ROOT / "config" / "settings.yaml")


def test_rain_rate_is_integrated_into_hourly_totals():
    # The 2026-11-12 Beach shower, per-minute intensity in in/h (from Beach HA).
    ts = pd.date_range("2026-11-12T23:55:53Z", periods=13, freq="min")
    rate_in_h = [0.01378, 0.05687, 0.05451, 0.01247, 0.01663, 0.04755, 0.06217, 0.03259, 0.02535,
                 0.01373, 0.00551, 0.00204, 0.0]
    obs = pd.DataFrame({"ts": ts, "value": [to_canonical("rain_rate", "in/h", v) for v in rate_in_h]})
    he = pd.DatetimeIndex(["2026-11-13T00:00Z", "2026-11-13T01:00Z"])
    cov = [(datetime(2026, 11, 12, 22, tzinfo=UTC), datetime(2026, 11, 13, 2, tzinfo=UTC))]
    h = hourly_rollup(obs, "rate", he, cov)
    total_in = h["value"].sum() / 25.4
    # The per-minute accumulations summed to 0.0057 in; HA's utility meter said 0.0018.
    assert total_in == pytest.approx(0.0057, rel=0.08)
    assert h["complete"].all()
    empty = hourly_rollup(obs.iloc[0:0], "rate", he, cov)
    assert list(empty["value"]) == [None, None]               # no readings at all: unknown, not 0
    quiet = hourly_rollup(pd.DataFrame({"ts": [ts[-1]], "value": [0.0]}), "rate",
                          pd.DatetimeIndex(["2026-11-13T02:00Z"]), cov + [(cov[0][1], datetime(2026, 11, 13, 3, tzinfo=UTC))])
    assert quiet["value"].iloc[0] == 0.0


def test_beach_settings_turn_off_what_beach_does_not_have():
    s = BEACH
    assert s.goes.source == "mrms" and not s.goes.visible.enabled and s.arome is None and s.stations == []
    assert not (s.nowcast.background.enabled or s.nowcast.nearcast.enabled or s.nowcast.terrain.enabled)
    assert not s.catchment.enabled and not s.web.gate_tracker
    assert s.pairing["precipitation"] == "rain_rate" and s.verification.calibration.require_key == "rain_rate"
    assert "ncep_hrrr_conus" in s.forecast_models() and "ncep_nbm_conus" in s.forecast_models()
    assert s.home_assistant.source_name == "ha:beach" and s.climate.source_name == "era5_beach"
    # The house position comes from .env only.
    text = (ROOT / "config" / "beach" / "settings.yaml").read_text(encoding="utf-8")
    assert "36.368" not in text and "75.826" not in text


def test_beach_publishes_only_what_it_has_under_its_own_names():
    ids = sorted(c["default_entity_id"] for c in discovery_payloads(BEACH).values())
    assert len(ids) == 13 and all(i.split(".")[1].startswith("beach_") for i in ids)
    assert "sensor.beach_rain_prob_1h" in ids and "sensor.beach_nowcast_status" in ids
    assert not any("catch" in i for i in ids)                         # no cistern at Beach
    topics = list(discovery_payloads(BEACH))
    assert all("/beach/" in t for t in topics)
    st = build_state(None, BEACH, None, {"median_mm": 1.2, "models": 6})
    assert st["state"]["forecast_rain_24h"] == 1.2 and st["layers"]["models"]


def test_nevis_entities_are_unchanged_by_the_per_site_naming():
    d = discovery_payloads(NEVIS)
    ids = {c["default_entity_id"] for c in d.values()}
    assert len(ids) == 15 and "binary_sensor.nevis_rain_soon" in ids and "sensor.nevis_rain_prob_1h" in ids and "sensor.nevis_catchment_ratio" in ids
    c = next(c for c in d.values() if c["default_entity_id"] == "sensor.nevis_rain_prob_1h")
    assert c["unique_id"] == "nevis_rain_prob_1h" and c["device"]["identifiers"] == ["nevis_forecast"]
    assert c["device"]["name"] == "Nevis forecast"


def test_compose_has_the_beach_profile_with_its_own_ha_db_and_data():
    d = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    b = d["services"]["beach"]
    assert b["profiles"] == ["beach"] and "/${BEACH_DB:-beach}" in b["environment"]["NEVIS_DSN"]
    assert b["environment"]["HA_URL"].startswith("${BEACH_HA_URL") and "beach-forecast" in b["volumes"][0]
    assert d["services"]["beach-web"]["profiles"] == ["beach"]


def test_stale_settings_check_does_not_compare_beach_with_nevis_defaults():
    from nevis_forecast.config import missing_sections

    assert missing_sections(ROOT / "config" / "beach" / "settings.yaml", ROOT / "config" / "settings.yaml") == []


def test_gap_report_treats_text_states_as_present():
    from nevis_forecast.obs.service import gap_report

    class DB:
        def coverage_intervals(self, src, a, b):
            return [(a, b)]

        def load_observations(self, src, key, a, b):
            if key == "precip_type":
                return pd.DataFrame({"ts": [a, a + (b - a) / 2], "value": [None, None], "state": ["none", "rain"]})
            return pd.DataFrame({"ts": [a], "value": [1.0], "state": [None]})

    r = gap_report(BEACH, DB(), 14)
    assert r.entity_unavailable_fraction["precip_type"] == 0.0 and r.passed


def test_beach_describes_its_nowcast_as_mrms_radar_not_the_satellite_proxy():
    from nevis_forecast.verify.report import load_nowcast

    class DB:
        def nowcast_points(self, point, start, end):
            return pd.DataFrame([{"issued_at": start}])

    t = datetime(2026, 12, 7, tzinfo=UTC)
    notes: list[str] = []
    load_nowcast(BEACH, DB(), t, t, notes)
    assert "MRMS" in notes[0] and "trade-wind" not in notes[0] and "Satellite only" not in notes[0]
    notes = []
    load_nowcast(NEVIS, DB(), t, t, notes)
    assert "trade-wind" in notes[0]
    assert "MRMS" in build_state(None, BEACH, None, None)["attributes"]["source"]
