"""Initial soil moisture on the islands, set from the soil type instead of
the parent model.

GFS's 0.25° land mask has no land at St Kitts or Nevis (the nearest land
points are Antigua and Guadeloupe), so metgrid fills every land point on the
1 km grid from the nearest GFS land cell: the whole of both islands starts
with one soil moisture, Antigua's (flat and the driest island around), and
the 3 km grid the same. `soil.moisture: fraction` replaces it after real.exe
with a share of each cell's own soil type's range, from the wilting point
(0) to field capacity (1), on every layer, so the wet hills and the dry
coast start alike but each soil holds what it can. A sensitivity test, not a
measurement: there is no soil moisture analysis at this scale for Nevis.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .ncio import HDF5_SIGNATURE

# WRF 4.6 run/SOILPARM.TBL, STAS (Noah): ISLTYP → (WLTSMC, REFSMC, MAXSMC), m³/m³.
SOILPARM = {
    1: (0.010, 0.192, 0.339),   # sand
    2: (0.028, 0.283, 0.421),   # loamy sand
    3: (0.047, 0.312, 0.434),   # sandy loam
    4: (0.084, 0.360, 0.476),   # silt loam
    5: (0.061, 0.347, 0.484),   # silt
    6: (0.066, 0.329, 0.439),   # loam
    7: (0.069, 0.315, 0.404),   # sandy clay loam
    8: (0.120, 0.387, 0.464),   # silty clay loam
    9: (0.103, 0.382, 0.465),   # clay loam
    10: (0.100, 0.338, 0.406),  # sandy clay
    11: (0.126, 0.404, 0.468),  # silty clay
    12: (0.138, 0.412, 0.468),  # clay
    13: (0.066, 0.329, 0.439),  # organic
    15: (0.006, 0.170, 0.200),  # bedrock
    17: (0.030, 0.454, 0.468),  # playa
    18: (0.006, 0.170, 0.200),  # lava
    19: (0.010, 0.192, 0.339),  # white sand
}
# 14 water and 16 land ice keep what real.exe gave them.


def target(isltyp: np.ndarray, fraction: float) -> np.ndarray:
    """Soil moisture per cell for its soil type: wilting point + fraction of
    the way to field capacity. NaN where the type has no entry."""
    out = np.full(isltyp.shape, np.nan)
    for t, (wlt, ref, mx) in SOILPARM.items():
        out[isltyp == t] = min(wlt + fraction * (ref - wlt), mx)
    return out


def set_moisture(path: str | Path, fraction: float) -> dict:
    """Rewrite SMOIS and SH2O (unfrozen water: the same, in the tropics) on
    the land points of one wrfinput file, in place. Returns what changed."""
    path = Path(path)
    with path.open("rb") as fh:
        hdf5 = fh.read(8) == HDF5_SIGNATURE
    if hdf5:
        import h5py

        f = h5py.File(path, "r+")
        get, put = (lambda n: f[n][()]), (lambda n, a: f[n].__setitem__(Ellipsis, a))
    else:
        from scipy.io import netcdf_file

        f = netcdf_file(path, "a", mmap=False)
        get = lambda n: np.array(f.variables[n].data)  # noqa: E731
        # The soil fields sit on the Time record dimension, which scipy's
        # writer can't index with `...`: write them record by record.
        put = lambda n, a: f.variables[n].__setitem__(slice(None), a)  # noqa: E731
    try:
        land = get("LANDMASK")[0] > 0.5
        want = target(get("ISLTYP")[0], fraction)
        cells = land & np.isfinite(want)
        sm = get("SMOIS")
        before = sm[0][:, cells]
        for name in ("SMOIS", "SH2O"):
            a = get(name)
            a[0][:, cells] = want[cells].astype(a.dtype)
            put(name, a)
    finally:
        f.close()
    r = lambda x: round(float(x), 3)  # noqa: E731
    return {"file": path.name, "fraction": fraction, "land_points": int(cells.sum()),
            "before": {"min": r(before.min()), "mean": r(before.mean()), "max": r(before.max())} if cells.any() else None,
            "after": {"min": r(want[cells].min()), "mean": r(want[cells].mean()), "max": r(want[cells].max())}
            if cells.any() else None}


def apply(run_dir: Path, domains: list[int], fraction: float) -> list[dict]:
    """After real.exe: every listed domain's wrfinput, with a note of it in
    soil.json beside the run log."""
    out = [set_moisture(run_dir / f"wrfinput_d{d:02d}", fraction) for d in domains]
    (run_dir / "soil.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
