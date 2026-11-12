"""Which grid cells are land. Islands look like cloud to the low-cloud test
(warm by day, cool by night), so it only looks at the sea.

The mask ships with the package: Météo-France AROME-Antilles terrain height
on its 0.025° grid (|h| > 0.5 m = land), 15.5–19 N, 65–58.5 W. Licence:
Etalab Open Licence 2.0. Outside that box everything counts as sea.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from .geo import Grid


@lru_cache(maxsize=1)
def _source():
    with files("nevis_forecast.goes").joinpath("landmask_antilles.npz").open("rb") as f, np.load(f) as z:
        shape = tuple(int(x) for x in z["shape"])
        m = np.unpackbits(z["bits"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
        return m, float(z["lat_max"]), float(z["lon_min"]), float(z["step"])


@lru_cache(maxsize=8)
def land_mask(grid: Grid) -> np.ndarray:
    m, lat_max, lon_min, step = _source()
    la, lo = np.meshgrid(grid.lats, grid.lons, indexing="ij")
    r = np.round((lat_max - la) / step).astype(int)
    c = np.round((lo - lon_min) / step).astype(int)
    ok = (r >= 0) & (r < m.shape[0]) & (c >= 0) & (c < m.shape[1])
    out = np.zeros(la.shape, dtype=bool)
    out[ok] = m[r[ok], c[ok]]
    out.setflags(write=False)
    return out
