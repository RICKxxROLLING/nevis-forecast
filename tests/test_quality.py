from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nevis_forecast.config import load_settings
from nevis_forecast.verify import quality as q

CONFIG = Path(__file__).resolve().parents[1] / "config" / "settings.yaml"
T0 = datetime(2026, 12, 1, tzinfo=UTC)
S = load_settings(CONFIG)


def hrs(n, start=T0):
    return pd.date_range(start + timedelta(hours=1), periods=n, freq="h", tz="UTC")


def test_stuck_humidity_is_flagged_but_a_quiet_night_is_not():
    idx = hrs(48)
    # Humidity at 100 every report for two days.
    obs = pd.DataFrame({"ts": idx - pd.Timedelta(minutes=30), "value": 100.0})
    flags = q.stuck_hours("pws3_humidity", obs, idx, T0, idx[-1].to_pydatetime(), 24)
    assert flags and {f.flag for f in flags} == {"stuck"} and "100" in flags[0].detail
    # Temperature in whole degrees, flat for 11 h overnight: not stuck.
    vals = [24.0] * 11 + [25.0, 26.0] * 18 + [27.0]
    t = pd.DataFrame({"ts": idx[:len(vals)] - pd.Timedelta(minutes=30), "value": vals})
    assert q.stuck_hours("pws3_temperature", t, idx[:len(vals)], T0, idx[len(vals) - 1].to_pydatetime(), 24) == []


def test_out_of_range():
    h = pd.DataFrame({"hour_end": hrs(3), "value": [1.0, -2.0, 500.0], "complete": True})
    assert [f.detail.split()[0] for f in q.out_of_range("k", h, 0, 120)] == ["-2", "500"]


def _rain(values, n=12):
    return pd.Series(values + [0.0] * (n - len(values)), index=hrs(n), dtype="float64")


def test_lone_wet_needs_every_neighbour_and_the_radar_dry():
    keys = {"A": "a", "B": "b", "C": "c"}
    rain = {"A": _rain([0, 0, 0, 8.0]), "B": _rain([]), "C": _rain([])}
    dry = {n: _rain([]) for n in rain}
    flags = q.rain_neighbours(rain, keys, dry, 5, 2, 1)
    assert [(f.key, f.flag) for f in flags] == [("a", "lone_wet")]
    # The radar saw something nearby: a real local shower, keep it.
    wet = dict(dry, A=_rain([0, 0, 0, 0.5]))
    assert q.rain_neighbours(rain, keys, wet, 5, 2, 1) == []
    # One neighbour also had rain within the hour: keep it.
    rain2 = dict(rain, C=_rain([0, 0, 0, 0, 0.3]))
    assert q.rain_neighbours(rain2, keys, dry, 5, 2, 1) == []
    # No radar at all: never flag on gauges alone.
    assert q.rain_neighbours(rain, keys, None, 5, 2, 1) == []


def test_a_gauge_with_no_data_does_not_blind_the_others():
    # D was just added (or is offline): no hours at all. A is still judged
    # against B and C, and D itself is never judged.
    keys = {"A": "a", "B": "b", "C": "c", "D": "d"}
    nothing = pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))
    rain = {"A": _rain([0, 0, 0, 8.0]), "B": _rain([]), "C": _rain([]), "D": nothing}
    dry = {n: _rain([]) for n in rain}
    assert [(f.key, f.flag) for f in q.rain_neighbours(rain, keys, dry, 5, 2, 1)] == [("a", "lone_wet")]
    # With only one neighbour reporting there is no verdict.
    rain1 = dict(rain, C=nothing)
    assert q.rain_neighbours(rain1, keys, dry, 5, 2, 1) == []


def test_missed_rain_when_everyone_else_and_the_radar_were_wet():
    keys = {"A": "a", "B": "b", "C": "c"}
    rain = {"A": _rain([]), "B": _rain([0, 3, 4, 3]), "C": _rain([0, 2.5, 5, 2])}
    radar = {"A": _rain([0, 2, 3, 2]), "B": _rain([]), "C": _rain([])}
    flags = [f for f in q.rain_neighbours(rain, keys, radar, 5, 2, 1) if f.flag == "missed"]
    assert {f.key for f in flags} == {"a"} and len(flags) >= 1
    # An unknown hour next to it: no verdict.
    rain["A"].iloc[1] = np.nan
    rain["A"].iloc[3] = np.nan
    assert [f for f in q.rain_neighbours(rain, keys, radar, 5, 2, 1) if f.flag == "missed" and f.hour_end == hrs(12)[2]] == []


def test_ratio_flags_the_outlier_not_its_neighbours():
    # 10 days; B catches 4x the others.
    n = 24 * 10
    base = np.zeros(n)
    base[::24] = 3.0
    rain = {"A": pd.Series(base, index=hrs(n)), "B": pd.Series(base * 4, index=hrs(n)),
            "C": pd.Series(base * 1.2, index=hrs(n))}
    flags = q.rain_ratio(rain, {"A": "a", "B": "b", "C": "c"}, "America/St_Kitts", 7, 10, 3)
    assert flags and {f.key for f in flags} == {"b"} and {f.flag for f in flags} == {"ratio"}
    # Two gauges are not enough to say which one is wrong.
    assert q.rain_ratio({k: rain[k] for k in "AB"}, {"A": "a", "B": "b"}, "America/St_Kitts", 7, 10, 3) == []


def test_ratio_compares_gauges_over_the_same_hours():
    idx = hrs(24 * 7, datetime(2026, 12, 1, 4, tzinfo=UTC))
    wet = np.zeros(len(idx))
    wet[24:30], wet[100] = 8.0, 2.0
    off = wet.copy()
    off[20:40] = np.nan                               # offline through the wet spell
    keys = {"A": "a", "B": "b", "C": "c", "D": "d"}
    rain = {"A": pd.Series(wet, index=idx), "B": pd.Series(wet, index=idx), "C": pd.Series(off, index=idx)}
    assert q.rain_ratio(rain, keys, "America/St_Kitts", 7, 1, 3) == []
    # A gauge added this week neither gets flagged nor hides a bad one.
    new = wet.copy()
    new[:130] = np.nan
    rain = {**rain, "C": pd.Series(wet * 0.1, index=idx), "D": pd.Series(new, index=idx)}
    assert {f.key for f in q.rain_ratio(rain, keys, "America/St_Kitts", 7, 1, 3)} == {"c"}


class FakeDB:
    """Raw hourly rows; flags are applied the way the database does."""

    def __init__(self, hourly, obs):
        self.hourly, self.obs, self.flags = hourly, obs, pd.DataFrame(columns=["key", "hour_end", "flag", "detail"])

    def load_observations(self, src, key, start, end):
        return self.obs.get(key, pd.DataFrame(columns=["ts", "value"]))

    def load_obs_hourly(self, key, start, end, raw=False):
        h = self.hourly.get(key, pd.DataFrame(columns=["hour_end", "value", "complete"])).copy()
        if h.empty:
            return h
        h = h[(h["hour_end"] > pd.Timestamp(start)) & (h["hour_end"] <= pd.Timestamp(end))]
        if not raw and not self.flags.empty:
            bad = set(self.flags.loc[self.flags["key"] == key, "hour_end"])
            h = h.assign(complete=h["complete"] & ~h["hour_end"].isin(bad))
        return h

    def replace_qc_flags(self, start, end, rows):
        self.flags = pd.DataFrame(rows, columns=["key", "hour_end", "flag", "detail"])
        self.flags["hour_end"] = pd.to_datetime(self.flags["hour_end"], utc=True)

    def load_qc_flags(self, start, end):
        return self.flags


def test_run_flags_and_a_gauge_reads_them_back_as_incomplete():
    idx = hrs(72)
    v = np.zeros(72)
    v[40] = 9.0                    # Pond Hill alone, radar dry
    hourly = {k: pd.DataFrame({"hour_end": idx, "value": vv, "complete": True})
              for k, vv in {"pws3_rain_today": v, "pws_rain_today": np.zeros(72), "pws2_rain_today": np.zeros(72)}.items()}
    obs = {"pws3_humidity": pd.DataFrame({"ts": idx - pd.Timedelta(minutes=10), "value": 100.0})}
    db = FakeDB(hourly, obs)
    radar = {n: pd.Series(0.0, index=idx) for n in ("ISAINT9262", "ISAINTTH45", "ISAINTGE361")}
    end = idx[-1].to_pydatetime()
    flags = q.evaluate(S, db, end - timedelta(days=3), end, end, radar=radar)
    db.replace_qc_flags(None, None, [f.row() for f in flags])
    kinds = {(f.key, f.flag) for f in flags}
    assert ("pws3_rain_today", "lone_wet") in kinds and ("pws3_humidity", "stuck") in kinds
    h = db.load_obs_hourly("pws3_rain_today", end - timedelta(days=3), end)
    assert not bool(h.loc[h["hour_end"] == idx[40], "complete"].iloc[0])
    assert int(h["complete"].sum()) == 71
    hl = q.health(S, db, end)
    ge = next(s for s in hl["stations"] if s["station"] == "ISAINTGE361")
    assert ge["flags"]["lone_wet"] == 1
    # The shipped config scores the Nevis Cottage station, not Pond Hill.
    assert [st["station"] for st in hl["stations"] if st["scored"]] == ["ISAINT11995"]
    assert {"key": "pws3_humidity", "flags": ["stuck"]} in ge["sensors"]
