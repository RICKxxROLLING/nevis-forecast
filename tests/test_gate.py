"""Phase 3 gate tracker: progress counting, the paired resolution test, and
that the verdict never claims more than the evidence supports."""

import numpy as np
import pandas as pd

from nevis_forecast.verify import gate as g

TZ = "America/St_Kitts"
C = g.GateCriteria(bootstrap=500)


def hourly(days: int, start="2026-05-01", rain=lambda d: 2.0 if d % 3 == 0 else 0.0, drop_day=None):
    hrs = pd.date_range(pd.Timestamp(start, tz=TZ) + pd.Timedelta(hours=1), periods=24 * days, freq="h").tz_convert("UTC")
    vals = np.array([rain(i // 24) / 24 for i in range(len(hrs))])
    complete = np.ones(len(hrs), bool)
    if drop_day is not None:
        complete[drop_day * 24 + 5] = False
    return pd.DataFrame({"hour_end": hrs, "value": vals, "complete": complete})


def test_progress_counts_complete_local_days_by_season():
    h = hourly(62, start="2026-05-01")          # 31 days of May (dry) + 31 of June (wet)
    p = g.progress(h, TZ, C)
    items = {it["name"]: it for it in p["items"]}
    assert items["complete days"]["have"] == 62
    assert items["dry-season days (Dec–May)"]["have"] == 31
    assert items["wet-season days (Jun–Nov)"]["have"] == 31
    assert not p["ready"]
    h2 = hourly(10, drop_day=4)
    assert {it["name"]: it for it in g.progress(h2, TZ, C)["items"]}["complete days"]["have"] == 9


def _cases(n, regional_err, global_err, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.gamma(0.8, 3.0, n)
    return pd.DataFrame({"observed": obs,
                         "arome": obs + rng.normal(0, regional_err, n),
                         "gfs": obs + rng.normal(0, global_err, n),
                         "icon": obs + rng.normal(0, global_err * 1.3, n)})


def test_resolution_test_detects_a_real_edge_and_ignores_noise():
    helps = g.paired_resolution_test(_cases(120, 0.5, 2.0), "arome", ["gfs", "icon"], C)
    assert helps["state"] == "helps" and helps["ci95_mm"][1] < 0 and helps["best_global"] == "gfs"
    same = g.paired_resolution_test(_cases(120, 1.0, 1.0, seed=3), "arome", ["gfs"], C)
    assert same["state"] in ("unclear", "hurts", "helps")
    lo, hi = same["ci95_mm"]
    assert lo < hi
    early = g.paired_resolution_test(_cases(30, 0.5, 2.0), "arome", ["gfs"], C)
    assert early["state"] == "early"       # never a verdict on too few days
    assert g.paired_resolution_test(_cases(5, 0.5, 2.0), "arome", ["gfs"], C)["state"] == "unknown"


def test_trial_model_gets_its_own_resolution_test_outside_the_verdict():
    cases = _cases(120, 0.5, 2.0).rename(columns={"arome": "wrf_1km"})
    cases["arome"] = cases["observed"] + np.random.default_rng(9).normal(0, 2.0, len(cases))
    h = hourly(1)
    import unittest.mock as um
    with um.patch.object(g, "day_ahead_cases", return_value=cases):
        out = g.evaluate(h, {}, ["gfs", "icon"], "arome", TZ, c=C, trial=["wrf_1km"])
    t = out["resolution_trial"]["wrf_1km"]
    assert t["state"] == "helps" and "1 km" in t["text"]
    assert out["resolution"]["state"] != "helps"      # the verdict still uses AROME only
    assert "the 2.5 km model" not in t["text"]


def test_verdict_cannot_open_the_gate_without_phase2():
    ready = {"ready": True}
    helps = {"state": "helps"}
    stats = [{"model": "gfs", "bias_ratio": 0.9}]
    assert g.verdict(ready, helps, stats, ["gfs"], phase2_built=False)["state"] == "leaning_toward"
    assert g.verdict(ready, helps, stats, ["gfs"], phase2_built=True)["state"] == "open"
    v = g.verdict({"ready": False}, {"state": "unknown"}, [], ["gfs"], False)
    assert v["state"] == "too_early" and any("Phase 2" in r for r in v["reasons"])


def test_consistent_underforecast_leans_away():
    v = g.verdict({"ready": False}, {"state": "early"}, [{"model": "gfs", "bias_ratio": 0.5}], ["gfs"], False)
    assert v["state"] == "leaning_away" and any("under-forecast" in r for r in v["reasons"])


def test_station_contrast():
    a = hourly(20, rain=lambda d: 4.0 if d % 2 == 0 else 0.0)
    b = hourly(20, rain=lambda d: 1.5 if d % 4 == 0 else 0.0)
    c = g.station_contrast(a, b, TZ, C)
    assert c["n"] == 20 and c["ratio"] > 2 and 0 < c["disagree_fraction"] < 1
