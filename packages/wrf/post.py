"""wrfout files → an hourly house-point forecast, stored like any model.

WRF writes netCDF-4 (HDF5 underneath), so h5py reads it without another
dependency. Rain is accumulated from the start (RAINNC grid-scale + RAINC
cumulus), so hourly rain is the difference between consecutive hours,
valid at the END of the hour, the same as Open-Meteo and obs_hourly.

The point value is bilinear in the 1 km grid. On a Mercator grid latitude
varies only along rows and longitude only along columns, so the cell is
found from one column of XLAT and one row of XLONG.

The run's issue time (`fetched_at`) is when post-processing finished, not
the cycle time: that is when the forecast existed, and scoring it from the
cycle would credit it with hours it did not have.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np

from nevis_forecast.obs.openmeteo import FetchedRun

from .config import Store

NAME = re.compile(r"wrfout_(d\d\d)_(\d{4}-\d\d-\d\d_\d\d[:_]\d\d[:_]\d\d)$")


def out_files(run_dir: Path, domain: str) -> list[tuple[datetime, Path]]:
    found = []
    for p in run_dir.iterdir():
        m = NAME.match(p.name)
        if m and m.group(1) == domain:
            found.append((datetime.strptime(m.group(2).replace(":", "_"), "%Y-%m-%d_%H_%M_%S").replace(tzinfo=UTC), p))
    return sorted(found)


def _weights(axis: np.ndarray, v: float) -> tuple[int, float]:
    """Lower index and fraction along a monotonic axis; raises outside it."""
    asc = axis[-1] > axis[0]
    a = axis if asc else axis[::-1]
    if not a[0] <= v <= a[-1]:
        raise ValueError(f"point {v} is outside the domain ({a[0]:.3f}–{a[-1]:.3f})")
    i = min(int(np.searchsorted(a, v) - 1), len(a) - 2)
    i = max(i, 0)
    f = (v - a[i]) / (a[i + 1] - a[i])
    if not asc:
        i, f = len(a) - 2 - i, 1 - f
    return i, f


class PointSampler:
    def __init__(self, lat2d: np.ndarray, lon2d: np.ndarray, lat: float, lon: float):
        self.j, self.fy = _weights(lat2d[:, 0], lat)
        self.i, self.fx = _weights(lon2d[0, :], lon)
        jn = self.j + (1 if self.fy >= 0.5 else 0)
        inn = self.i + (1 if self.fx >= 0.5 else 0)
        self.nearest = (jn, inn)
        self.grid_lat = float(lat2d[jn, inn])
        self.grid_lon = float(lon2d[jn, inn])

    def __call__(self, field: np.ndarray) -> float:
        j, i, fy, fx = self.j, self.i, self.fy, self.fx
        v = ((1 - fy) * ((1 - fx) * field[j, i] + fx * field[j, i + 1])
             + fy * ((1 - fx) * field[j + 1, i] + fx * field[j + 1, i + 1]))
        return float(v)


def rh_percent(t2_k: float, q2: float, psfc_pa: float) -> float:
    """Relative humidity from 2 m mixing ratio, temperature and pressure."""
    e = q2 * (psfc_pa / 100) / (0.622 + q2)
    tc = t2_k - 273.15
    es = 6.112 * math.exp(17.67 * tc / (tc + 243.5))
    return max(0.0, min(100.0, 100 * e / es))


def wind(u: float, v: float) -> tuple[float, float]:
    """Speed (m/s) and the direction it blows FROM (degrees). On a Mercator
    grid the grid axes are true east and north, so no rotation is needed."""
    return math.hypot(u, v), (math.degrees(math.atan2(-u, -v)) + 360) % 360


def read_point(files: list[tuple[datetime, Path]], lat: float, lon: float) -> dict:
    if len(files) < 2:
        raise ValueError("need at least two output times to make hourly rain")
    sampler = None
    rows = []
    for t, path in files:
        with h5py.File(path, "r") as f:
            if sampler is None:
                sampler = PointSampler(f["XLAT"][0], f["XLONG"][0], lat, lon)
                hgt = float(f["HGT"][0][sampler.nearest])
            g = lambda k: sampler(f[k][0])
            u, v = g("U10"), g("V10")
            spd, dirn = wind(u, v)
            rows.append({"t": t, "acc": g("RAINNC") + g("RAINC"), "t2": g("T2") - 273.15,
                         "rh": rh_percent(g("T2"), g("Q2"), g("PSFC")), "ws": spd, "wd": dirn})
    return {"rows": rows, "grid_lat": sampler.grid_lat, "grid_lon": sampler.grid_lon, "grid_elevation": hgt}


def build_run(store: Store, point: dict, lat: float, lon: float, cycle: datetime, issued: datetime) -> FetchedRun:
    rows = point["rows"]
    values: list[tuple[str, datetime, float | None]] = []
    for prev, cur in zip(rows, rows[1:]):
        hours = (cur["t"] - prev["t"]).total_seconds() / 3600
        if abs(hours - 1) > 1e-6:
            raise ValueError(f"output not hourly: {prev['t']} → {cur['t']}")
        t = cur["t"]
        by_var = {
            # A tiny negative from float round-off is no rain, not an error.
            "precipitation": max(0.0, cur["acc"] - prev["acc"]),
            "temperature_2m": cur["t2"],
            "relative_humidity_2m": cur["rh"],
            "wind_speed_10m": cur["ws"],
            "wind_direction_10m": cur["wd"],
        }
        for var in store.variables:
            values.append((var, t, round(by_var[var], 3)))
    record = {"cycle": cycle.isoformat(), "point": [lat, lon],
              "values": [[v, t.isoformat(), x] for v, t, x in values]}
    blob = json.dumps(record).encode()
    run_row = {
        "provider": store.provider, "model": store.model,
        "latitude": lat, "longitude": lon,
        "fetched_at": issued.replace(microsecond=0),
        "model_init_time": cycle,
        "grid_latitude": point["grid_lat"], "grid_longitude": point["grid_lon"],
        "grid_elevation": point["grid_elevation"],
        "response_sha256": hashlib.sha256(blob).hexdigest(),
        "raw_gz": gzip.compress(blob),
    }
    return FetchedRun(run=run_row, values=values)
