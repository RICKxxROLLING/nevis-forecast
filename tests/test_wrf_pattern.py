"""The 1 km model's rain pattern as the warm-shower terrain factor."""

import gzip
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from nevis_forecast.config import Terrain
from nevis_forecast.nowcast import wrf_pattern
from nevis_forecast.wrf import post

CYCLE = datetime(2026, 11, 24, 0, tzinfo=UTC)
SHAPE = (45, 53)                                   # 17.42 → 16.98, −62.90 → −62.38 at 0.01°
LAND = (slice(20, 30), slice(25, 35))              # a block of "island"
WINDWARD = (25, 33)                                # inside it


def cell(lat, lon):
    return int(round((17.42 - lat) / 0.01)), int(round((lon + 62.90) / 0.01))


def latlon(j, i):
    return 17.42 - j * 0.01, -62.90 + i * 0.01


def row(rain_by_hour, cycle=CYCLE):
    n, m = SHAPE
    land = np.zeros(SHAPE, bool)
    land[LAND] = True
    return {"cycle": cycle, "model": "wrf_1km", "shape": [n, m], "step_deg": 0.01,
            "bounds": {"lat_min": 16.98, "lat_max": 17.42, "lon_min": -62.90, "lon_max": -62.38},
            "valid_end": [cycle + timedelta(hours=h) for h in range(1, len(rain_by_hour) + 1)],
            "rain_u8": gzip.compress(post.encode_rain(np.array(rain_by_hour, "float32")).tobytes()),
            "land_gz": gzip.compress(np.packbits(land).tobytes())}


def field(sea=0.2, land=0.3, windward=0.4, hours=54):
    r = np.full((hours, *SHAPE), sea, "float32")
    r[:, LAND[0], LAND[1]] = land
    r[:, WINDWARD[0], WINDWARD[1]] = windward
    return r


T = Terrain(wrf_smooth_km=0.0)                     # no smoothing: exact numbers


def q(mm):
    """An amount as the 8-bit map stores it (coarse at small amounts)."""
    return float(post.decode_rain(post.encode_rain(np.array([mm], "float32")))[0])


def expect(here, sea=0.2):
    return (q(here) + T.wrf_eps_mm) / (q(sea) + T.wrf_eps_mm)


def test_pattern_is_rain_against_the_open_sea():
    now = CYCLE + timedelta(hours=20)
    p, info = wrf_pattern.build([row(field())], now, T)
    assert info["status"] == "ok" and p is not None
    assert p.factor(*latlon(0, 0)) == pytest.approx(1.0)                            # open sea
    assert p.factor(*latlon(22, 27)) == pytest.approx(expect(0.3))                  # island
    assert p.factor(*latlon(*WINDWARD)) == pytest.approx(expect(0.4))               # windward slope
    assert p.factor(18.0, -62.6) is None                                            # off the map
    assert info["runs"] == [CYCLE.isoformat()] and info["hours"] == 54 - 6          # past spin-up only


def test_factor_is_clipped_like_the_formula():
    p, _ = wrf_pattern.build([row(field(sea=0.0, land=3.0, windward=20.0))], CYCLE + timedelta(hours=20), T)
    assert p.factor(*latlon(*WINDWARD)) == T.factor_max


def test_dry_runs_fall_back_to_the_formula():
    p, info = wrf_pattern.build([row(field(sea=0.0, land=0.0, windward=0.0))], CYCLE + timedelta(hours=20), T)
    assert p is None and info["status"] == "dry"


def test_spin_up_hours_are_left_out():
    r = field()
    r[:6, WINDWARD[0], WINDWARD[1]] = 50.0                     # a downpour inside the spin-up: ignored
    p, _ = wrf_pattern.build([row(r)], CYCLE + timedelta(hours=20), T)
    assert p.factor(*latlon(*WINDWARD)) == pytest.approx(expect(0.4))


def test_recent_runs_are_averaged_and_old_ones_dropped():
    now = CYCLE + timedelta(days=1, hours=12)
    newer = row(field(windward=0.5), cycle=CYCLE + timedelta(days=1))
    p, info = wrf_pattern.build([newer, row(field(windward=0.3))], now, T)
    assert info["runs"] == [(CYCLE + timedelta(days=1)).isoformat(), CYCLE.isoformat()]
    both = (q(0.5) + q(0.3)) / 2
    assert p.factor(*latlon(*WINDWARD)) == pytest.approx((both + T.wrf_eps_mm) / (q(0.2) + T.wrf_eps_mm))
    # Runs older than wrf_days, or not started yet, are not used.
    p, info = wrf_pattern.build([row(field())], CYCLE + timedelta(days=4), T)
    assert p is None and info["status"] == "unavailable"
    p, info = wrf_pattern.build([row(field())], CYCLE - timedelta(hours=1), T)
    assert p is None


def test_blend_weights():
    p, _ = wrf_pattern.build([row(field())], CYCLE + timedelta(hours=20), T)
    lat, lon = latlon(*WINDWARD)
    w = p.factor(lat, lon)
    assert p.weight == 0.5                                             # half and half by default
    assert p.blend(1.3, lat, lon) == pytest.approx((1.3 * w) ** 0.5)
    p.weight = 1.0
    assert p.blend(1.3, lat, lon) == pytest.approx(w)                 # weight 1: the 1 km map
    p.weight = 0.0
    assert p.blend(1.3, lat, lon) == pytest.approx(1.3)               # weight 0: the formula
    assert p.blend(1.3, 18.0, -62.6) == 1.3                           # off the map: the formula
