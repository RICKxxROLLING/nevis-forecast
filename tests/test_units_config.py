from pathlib import Path

import pytest

from nevis_forecast.config import load_settings
from nevis_forecast.units import UnitError, to_canonical

CONFIG = Path(__file__).resolve().parents[1] / "config" / "settings.yaml"


def test_conversions():
    assert to_canonical("rain", "in", 1) == pytest.approx(25.4)
    assert to_canonical("temperature", "°F", 212) == pytest.approx(100)
    assert to_canonical("pressure", "inHg", 29.92) == pytest.approx(1013.2, abs=0.1)
    assert to_canonical("speed", "mph", 10) == pytest.approx(4.4704)
    assert to_canonical("volume", "L", 3.785411784) == pytest.approx(1)
    assert to_canonical("percent", "%", 55) == 55


def test_unknown_unit_is_loud():
    with pytest.raises(UnitError):
        to_canonical("rain", "furlongs", 1)


def test_shipped_settings_load():
    s = load_settings(CONFIG)
    assert "best_match" not in s.open_meteo.models
    assert len(s.open_meteo.models) >= 4
    assert s.pairing["precipitation"] == "pws3_rain_today"
    # Wind is not scored against a sheltered station.
    assert "wind_speed_10m" not in s.pairing
    assert all(st.alive_keys for st in s.stations)


def test_best_match_rejected(tmp_path):
    txt = CONFIG.read_text(encoding="utf-8").replace("    - ecmwf_ifs025\n", "    - best_match\n", 1)
    p = tmp_path / "s.yaml"
    p.write_text(txt, encoding="utf-8")
    with pytest.raises(ValueError, match="best_match"):
        load_settings(p)


def test_stale_settings_file_is_detected(tmp_path):
    from nevis_forecast.config import missing_sections

    ref = tmp_path / "ref.yaml"
    ref.write_text("site: {}\ngoes: {}\nnowcast: {}\nmqtt: {}\n")
    old = tmp_path / "old.yaml"
    old.write_text("site: {}\n")
    assert missing_sections(old, ref) == ["goes", "nowcast", "mqtt"]
    assert missing_sections(ref, ref) == []
    # The checkout's own file is its own reference: nothing to report.
    assert missing_sections() == []
