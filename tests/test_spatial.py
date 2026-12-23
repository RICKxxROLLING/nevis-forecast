"""1 km maps against the radar: hourly radar totals, fractions skill score,
the per-area summary the /1km page reads."""

from datetime import UTC, datetime, timedelta

import numpy as np

from nevis_forecast.verify import spatial
from test_antilles import fname, odim

T0 = datetime(2026, 12, 1, 0, tzinfo=UTC)
BOUNDS = {"lat_min": 16.9, "lat_max": 17.3, "lon_min": -62.8, "lon_max": -62.4}


def shower(lat_c, lon_c, mm5=1.0, r=0.04):
    return lambda la, lo: np.where((abs(la - lat_c) < r) & (abs(lo - lon_c) < r), mm5, 0.0)


def archive(tmp_path, hours, fn, skip=()):
    for h in hours:
        for k in range(12):
            t = h - timedelta(minutes=5 * k)
            if (h, k) in skip:
                continue
            odim(fname(tmp_path, t), t, rain=fn)


def field(rain_fn, hours=12, model="wrf_1km"):
    g = spatial.FieldRun("nevis", model, T0, T0, [], np.zeros(0), np.zeros(0), np.zeros(0), BOUNDS, 0.01).grid
    la, lo = np.meshgrid(g.lats, g.lons, indexing="ij")
    rain = np.stack([rain_fn(la, lo) * 12 for _ in range(hours)]).astype("float32")   # mm in the hour
    land = (abs(la - 17.15) < 0.08) & (abs(lo + 62.58) < 0.08)
    terrain = np.where(land, 900 * np.exp(-((la - 17.15) ** 2 + (lo + 62.58) ** 2) / 0.002), 0.0)
    return spatial.FieldRun("nevis", model, T0, T0, [T0 + timedelta(hours=h + 1) for h in range(hours)], rain,
                            terrain.astype("float32"), land, BOUNDS, 0.01)


def test_radar_hour_sums_twelve_frames_and_needs_eleven(tmp_path):
    t = T0 + timedelta(hours=8)
    archive(tmp_path / "a", [t], shower(17.15, -62.58), skip={(t, 3)})
    rh = spatial.RadarHours(tmp_path / "a", tmp_path / "cache")
    g = field(shower(17.15, -62.58)).grid
    mm = rh.hour(g, t, now=t + timedelta(hours=1))
    la, lo = np.meshgrid(g.lats, g.lons, indexing="ij")
    centre = (abs(la - 17.15) < 0.02) & (abs(lo + 62.58) < 0.02)
    assert np.allclose(mm[centre], 12.0, atol=0.05)                 # 1 mm per 5 min, 11 frames, scaled
    assert list((tmp_path / "cache").rglob("*.npz"))                # cached once complete
    assert np.allclose(rh.hour(g, t), mm, equal_nan=True)           # and read back from the cache
    archive(tmp_path / "b", [t], shower(17.15, -62.58), skip={(t, 3), (t, 4)})
    assert spatial.RadarHours(tmp_path / "b").hour(g, t) is None    # 10 of 12: not scored


def test_fss_is_one_when_right_and_rewards_near_misses_at_larger_scales():
    yy, xx = np.mgrid[0:60, 0:60]
    ob = ((abs(yy - 30) < 4) & (abs(xx - 30) < 4)) * 3.0
    valid = np.ones_like(ob, bool)
    a, b = spatial.fss_parts(ob, ob, valid, 0.5, 5)
    assert a == 0 and b > 0                                         # perfect
    fc = np.roll(ob, 8, axis=1)                                      # the same shower 8 squares east
    f1 = [1 - x / y for x, y in [spatial.fss_parts(fc, ob, valid, 0.5, n) for n in (1, 11, 21)]]
    assert f1[0] < 0.05 and f1[0] < f1[1] < f1[2] and f1[2] > 0.6


def test_classify_marks_hits_misses_false_alarms_and_no_radar():
    fc = np.array([[3.0, 3.0, 0.0, 0.0, 3.0]])
    ob = np.array([[3.0, 0.0, 3.0, 0.0, np.nan]])
    assert spatial.classify(fc, ob, 0.5).tolist() == [[1, 3, 2, 0, 255]]


def test_evaluate_scores_after_the_spinup_and_counts_progress(tmp_path):
    hours = [T0 + timedelta(hours=h) for h in range(7, 13)]          # 7–12 h: day 1, after spin-up
    archive(tmp_path, hours, shower(17.15, -62.58))
    good, off = field(shower(17.15, -62.58)), field(shower(17.15, -62.45), model="wrf_off")
    out = spatial.evaluate([good, off], spatial.RadarHours(tmp_path), T0 + timedelta(days=1))
    g = out["nevis"]["wrf_1km"]["leads"]["day 1 (6–30 h)"]
    o = out["nevis"]["wrf_off"]["leads"]["day 1 (6–30 h)"]
    assert g["hours"] == 6 and g["wet_hours"] == 6                    # hours 1–6 are spin-up or have no radar
    # 500 m radar averaged onto 1 km squares softens the edges a little.
    assert g["fss"]["0.5"]["by_scale"]["1"] > 0.9 and 0.8 < g["fss"]["0.5"]["area_bias"] < 1.25
    assert o["fss"]["0.5"]["by_scale"]["1"] < 0.1 < o["fss"]["0.5"]["by_scale"]["21"]
    assert g["fss"]["0.5"]["useful_from_km"] == 1 and o["fss"]["0.5"]["useful_from_km"] != 1
    band = {b["band"]: b for b in g["height"]}
    assert band["over 1000 m"]["pixel_hours"] == 0 and 0.85 < band["500–1000 m"]["ratio"] < 1.15
    assert out["nevis"]["wrf_1km"]["nights"][0]["hours"] == 6


def test_hour_detail_for_the_page(tmp_path):
    t = T0 + timedelta(hours=8)
    archive(tmp_path, [t], shower(17.15, -62.58))
    d = spatial.hour_detail(field(shower(17.15, -62.58)), 7, spatial.RadarHours(tmp_path), T0 + timedelta(days=1))
    assert d["lead_h"] == 8 and d["valid_fraction"] > 0.9
    f = d["fss"]["0.5"]
    assert f["by_scale"]["1"] > 0.9 and f["hits"] > 0.85 * max(f["radar_px"], f["forecast_px"]) > 0


def test_gauge_check_pairs_radar_with_each_gauge(tmp_path):
    import pandas as pd

    from nevis_forecast.verify import onekm
    from test_antilles import S as SETTINGS

    st = next(x for x in SETTINGS.stations if x.rain_key)
    t1, t2 = T0 + timedelta(hours=1), T0 + timedelta(hours=2)
    # Hour 1: a shower over the gauge, 1 mm per 5 min on radar; hour 2: dry.
    archive(tmp_path, [t1], shower(st.latitude, st.longitude, mm5=0.1, r=0.03))
    archive(tmp_path, [t2], lambda la, lo: np.zeros_like(la))

    class DB:
        def load_obs_hourly(self, key, start, end):
            if key != st.rain_key:
                return pd.DataFrame(columns=["hour_end", "value", "complete"])
            return pd.DataFrame({"hour_end": [t1, t2], "value": [2.4, 0.0], "complete": [True, True]})

    s = SETTINGS.model_copy(update={"stations": [st]})
    g = onekm.gauge_check(s, DB(), spatial.RadarHours(tmp_path), [], T0 + timedelta(hours=3), 1)
    a = g["all"]
    assert a["pairs"] == 2 and a["gauge_wet_hours"] == 1 and a["caught_fraction"] == 1.0
    assert a["gauge_mm"] == 2.4 and 1.1 < a["radar_near_mm"] < 1.3          # radar saw half the gauge's rain
    assert 0.45 < a["radar_near_over_gauge"] < 0.55
    assert g["recent"][0]["station"] == st.name and g["recent"][0]["gauge_mm"] == 2.4
    assert a["peak_over_gauge"] is None               # no PEAK map for these hours: no ratio, not 0

    # PEAK has a map for the first of two wet hours: only that hour's gauge rain counts.
    class Wet(DB):
        def load_obs_hourly(self, key, start, end):
            return super().load_obs_hourly(key, start, end).assign(value=[2.0, 6.0])

    f = field(lambda la, lo: np.full_like(la, 1 / 12), hours=1)                    # 1 mm in the hour
    f.cycle = f.issued_at = T0 - timedelta(hours=1)
    f.valid_end = [t1]
    a = onekm.gauge_check(s, Wet(), spatial.RadarHours(tmp_path), [f], T0 + timedelta(hours=3), 1)["all"]
    assert a["gauge_mm"] == 8.0 and a["peak_over_gauge"] == 0.5


def test_screen_scores_each_experiment_beside_the_nightly_run(tmp_path, monkeypatch):
    from nevis_forecast.verify import screen
    from nevis_forecast.wrf.post import field_row, save_fields
    from test_antilles import S as SETTINGS

    hours = [T0 + timedelta(hours=h) for h in range(7, 13)]
    archive(tmp_path / "radar", hours, shower(17.15, -62.58))

    def row(model, rain_fn):
        f = field(rain_fn, hours=12)
        npz = tmp_path / f"{model.replace(':', '_')}.npz"
        save_fields({"valid_end": f.valid_end, "rain_mm": f.rain, "terrain_m": f.terrain, "land": f.land,
                     "bounds": f.bounds, "step_deg": f.step}, npz)
        return field_row(npz, T0, T0, model)

    rows = [row("wrf_1km_gp", lambda la, lo: shower(17.15, -62.58)(la, lo) * 0.3),     # nightly: too dry
            row("exp:B_gf_3km:wrf_1km_gp", shower(17.15, -62.58))]                    # experiment: right

    class DB:
        def wrf_verify_fields_since(self, since):
            return rows

        def wrf_fields_since(self, since):
            return []

        def load_obs_hourly(self, *a):
            return pd.DataFrame(columns=["hour_end", "value", "complete"])

    import pandas as pd
    out = screen.evaluate(SETTINGS, DB(), spatial.RadarHours(tmp_path / "radar"), T0 + timedelta(days=1),
                          T0 - timedelta(days=1))
    by = {r["name"]: r for r in out["rows"]}
    assert list(by) == ["control", "B_gf_3km"]
    assert by["control"]["wrf_1km_gp"]["rain_ratio"] < 0.4 < 0.8 < by["B_gf_3km"]["wrf_1km_gp"]["rain_ratio"]
    assert by["B_gf_3km"]["wrf_1km_gp"]["hours"] == by["control"]["wrf_1km_gp"]["hours"] == 6

    # A night only a side test ran (its own `cycles:`): the nightly's map
    # for it is its own row, so "control" stays the screen's nights.
    side = T0.strftime("%Y%m%d%H")
    monkeypatch.setattr(screen, "_side_cycles", lambda: {side})
    out = screen.evaluate(SETTINGS, DB(), spatial.RadarHours(tmp_path / "radar"), T0 + timedelta(days=1),
                          T0 - timedelta(days=1))
    names = [r["name"] for r in out["rows"]]
    assert names == ["control_side_nights", "B_gf_3km"]


def test_the_screens_nights_never_age_out(tmp_path, monkeypatch):
    """The nightly run's physics is chosen from fixed past nights: a moving
    45-day window must not drop them."""
    from nevis_forecast.verify import screen
    from test_antilles import S as SETTINGS

    asked = []

    class DB:
        def wrf_verify_fields_since(self, since):
            asked.append(since)
            return []

    spec = {"cycles": ["2026120200", "2026120100"], "experiments": {"X": {"cycles": ["2026113000"]}, "Y": {}}}
    monkeypatch.setattr(screen, "_spec", lambda: spec)
    late = datetime(2027, 3, 1, tzinfo=UTC)
    screen.evaluate(SETTINGS, DB(), None, late, late - timedelta(days=45))
    early = datetime(2026, 11, 1, tzinfo=UTC)
    screen.evaluate(SETTINGS, DB(), None, late, early)
    assert asked == [datetime(2026, 11, 30, tzinfo=UTC), early]
