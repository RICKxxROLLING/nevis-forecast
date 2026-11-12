"""Low (warm-topped) cloud over the sea: where trade-wind showers come from.

The IR rain proxy only sees cold tops. This module finds the shallow cumulus
it misses, so the model background chance can be scaled by whether such
cloud is actually upwind:

  * day: visible reflectance, corrected for the sun angle — small cumulus
    are bright against a dark sea at 0.5–1 km;
  * night (or no visible frame): IR, a pixel a few K colder than clear sea
    but warmer than the proxy's cold-top limit.

Land is excluded (islands look like cloud in both tests) and so are cold
tops (the satellite layer already covers those, and they hide what is below).
The field is 0/1 per cell on the IR grid, NaN where it cannot tell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from nevis_forecast.config import Background
from nevis_forecast.goes.geo import EARTH_KM_PER_DEG, Grid
from nevis_forecast.goes.landmask import land_mask
from nevis_forecast.goes.sun import solar_elevation


@dataclass
class LowCloud:
    field: np.ndarray        # on the IR grid: 1 low cloud, 0 clear sea, NaN unknown
    source: str              # "visible" | "infrared"
    time: datetime
    cover: float | None      # sea fraction covered, for display


def ir_low_cloud(tb: np.ndarray, grid: Grid, bg: Background, cold_k: float) -> np.ndarray:
    sea = ~land_mask(grid) & np.isfinite(tb)
    out = np.full(tb.shape, np.nan, dtype="float32")
    if sea.sum() < 50:
        return out
    clear = float(np.nanpercentile(tb[sea], 95))
    ok = sea & (tb >= cold_k)
    out[ok] = (tb[ok] < clear - bg.ir_cloud_delta_k).astype("float32")
    return out


def vis_cloud(refl: np.ndarray, vgrid: Grid, t: datetime, bg: Background, min_sun_deg: float) -> np.ndarray:
    """Cloud mask on the visible grid; NaN over land, missing data or where
    the sun is too low for the reflectance to mean anything."""
    la, lo = np.meshgrid(vgrid.lats, vgrid.lons, indexing="ij")
    el = solar_elevation(t, la, lo)
    sun = el >= min_sun_deg
    corr = refl / np.sin(np.radians(np.maximum(el, 1.0)))
    ok = sun & np.isfinite(refl) & ~land_mask(vgrid)
    out = np.full(refl.shape, np.nan, dtype="float32")
    out[ok] = (corr[ok] > bg.vis_cloud_reflectance).astype("float32")
    return out


def _onto(src: np.ndarray, sgrid: Grid, dgrid: Grid) -> np.ndarray:
    """Mean of `src` (NaN-aware) over a dgrid cell's footprint, sampled at
    every dgrid cell inside sgrid; NaN elsewhere."""
    from scipy.ndimage import uniform_filter

    k = max(1, int(round(dgrid.step_deg / sgrid.step_deg)) + 1)
    good = np.isfinite(src)
    s = uniform_filter(np.where(good, src, 0.0).astype("float64"), size=k, mode="nearest")
    n = uniform_filter(good.astype("float64"), size=k, mode="nearest")
    avg = np.where(n > 0.3, s / np.maximum(n, 1e-9), np.nan)
    la, lo = np.meshgrid(dgrid.lats, dgrid.lons, indexing="ij")
    r = np.round((sgrid.lat_max - la) / sgrid.step_deg).astype(int)
    c = np.round((lo - sgrid.lon_min) / sgrid.step_deg).astype(int)
    inside = (r >= 0) & (r < src.shape[0]) & (c >= 0) & (c < src.shape[1])
    out = np.full(la.shape, np.nan, dtype="float32")
    out[inside] = avg[r[inside], c[inside]]
    return out


def low_cloud(tb: np.ndarray, grid: Grid, t: datetime, bg: Background, cold_k: float,
              vis: tuple[datetime, np.ndarray, Grid] | None = None, min_sun_deg: float = 12.0) -> LowCloud:
    ir = ir_low_cloud(tb, grid, bg, cold_k)
    field, source = ir, "infrared"
    if vis is not None:
        vt, refl, vgrid = vis
        v = _onto(vis_cloud(refl, vgrid, vt, bg, min_sun_deg), vgrid, grid)
        use = np.isfinite(v) & np.isfinite(ir)    # sea, not under a cold top, sunlit
        if use.any():
            field = np.where(use, v, ir).astype("float32")
            source = "visible"
    cover = float(np.nanmean(field)) if np.isfinite(field).any() else None
    return LowCloud(field, source, t, cover)


def motion(fields: list[tuple[datetime, np.ndarray]], grid: Grid, min_cover: float = 0.03
           ) -> tuple[float, float] | None:
    """Domain-median motion of the low cloud (east, north km/h) from the last
    few fields, or None when there is too little cloud to track or the answer
    is implausible for trade-wind cumulus."""
    if len(fields) < 3:
        return None
    seq = fields[-3:]
    stack = np.stack([np.nan_to_num(f, nan=0.0) for _, f in seq])
    if float(stack[-1].mean()) < min_cover:
        return None
    dt_min = (seq[-1][0] - seq[0][0]).total_seconds() / 60 / 2
    if not 4 <= dt_min <= 20:
        return None
    from scipy.ndimage import gaussian_filter
    from pysteps import motion as ps_motion

    from .engine import _quiet

    smooth = np.stack([gaussian_filter(x, 1.5) for x in stack])
    with _quiet():
        V = ps_motion.get_method("vet")(smooth)
    k = grid.km_per_pixel * 60 / dt_min
    east, north = float(np.median(V[0])) * k, -float(np.median(V[1])) * k
    speed = math.hypot(east, north)
    if not 3 <= speed <= 80:
        return None
    return east, north


def coverage_along(field: np.ndarray, grid: Grid, lat: float, lon: float, east_kmh: float, north_kmh: float,
                   taus_h: np.ndarray, radius_km: float, min_cells: int = 5) -> np.ndarray:
    """Low-cloud fraction around where the air reaching (lat, lon) after
    each lead time τ is now: back along the steering vector. NaN where the
    disk is off the grid or has too few sea cells."""
    cos = math.cos(math.radians(lat))
    out = np.full(len(taus_h), np.nan)
    rp = int(math.ceil(radius_km / (grid.step_deg * EARTH_KM_PER_DEG))) + 1
    for i, tau in enumerate(taus_h):
        clat = lat - north_kmh * tau / EARTH_KM_PER_DEG
        clon = lon - east_kmh * tau / (EARTH_KM_PER_DEG * cos)
        if not grid.contains(clat, clon):
            continue
        r0, c0 = grid.fractional_index(clat, clon)
        r0, c0 = int(round(r0)), int(round(c0))
        rs = slice(max(r0 - rp, 0), r0 + rp + 1)
        cs = slice(max(c0 - rp, 0), c0 + rp + 1)
        la = grid.lats[rs][:, None]
        lo = grid.lons[cs][None, :]
        d2 = ((la - clat) * EARTH_KM_PER_DEG) ** 2 + ((lo - clon) * EARTH_KM_PER_DEG * cos) ** 2
        vals = field[rs, cs][d2 <= radius_km ** 2]
        vals = vals[np.isfinite(vals)]
        if len(vals) >= min_cells:
            out[i] = float(vals.mean())
    return out
