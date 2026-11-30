"""Météo-France Antilles radar frames, from the archive `obs.mfradar` keeps,
as rain rate on a nowcast grid.

Each archived LAME_D_EAU file is an ODIM HDF5 mosaic of the Le Moule
(Guadeloupe) and Diamant (Martinique) radars: the rain accumulated in the
5 minutes ending at its time, 0.01 mm units, on a 500 m Mercator grid, with
a per-pixel quality index (0–100). 65534 = no rain detected, 65535 = out
of radar range.

Mercator is separable (x depends only on longitude, y only on latitude), so
each nowcast cell is a rectangular block of radar pixels: the block's mean
over usable pixels is the cell's rate. Pixels out of range or below
`min_quality` are left out; a cell with none is missing (NaN).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geo import Grid

log = logging.getLogger(__name__)

PREFIX = "LAME_D_EAU_500_"
NO_RAIN, NO_DATA = 65534, 65535


def frame_time(path: Path) -> datetime | None:
    stem = path.name
    if not (stem.startswith(PREFIX) and stem.endswith(".h5")):
        return None
    try:
        return datetime.strptime(stem[len(PREFIX):-3], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _edges(projdef: str, ul: tuple[float, float], grid: Grid, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Radar row and column index of every nowcast cell edge (clipped)."""
    import pyproj

    P = pyproj.Proj(projdef)
    x0, y0 = P(ul[1], ul[0])
    h = grid.step_deg / 2
    lat_e = np.concatenate([grid.lats + h, [grid.lats[-1] - h]])          # north → south
    lon_e = np.concatenate([grid.lons - h, [grid.lons[-1] + h]])          # west → east
    xs = np.array([P(lo, 15.0)[0] for lo in lon_e])
    ys = np.array([P(-62.0, la)[1] for la in lat_e])
    cols = np.clip(np.round((xs - x0) / 500.0).astype(int), 0, shape[1])
    rows = np.clip(np.round((y0 - ys) / 500.0).astype(int), 0, shape[0])
    return rows, cols


def _block_mean(v: np.ndarray, ok: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Mean of v over ok pixels in each [rows[i]:rows[i+1], cols[j]:cols[j+1]] block."""
    cs = np.zeros((v.shape[0] + 1, v.shape[1] + 1))
    cn = np.zeros_like(cs)
    cs[1:, 1:] = np.where(ok, v, 0.0).cumsum(0).cumsum(1)
    cn[1:, 1:] = ok.cumsum(0).cumsum(1)
    r0, r1 = rows[:-1, None], rows[1:, None]
    c0, c1 = cols[None, :-1], cols[None, 1:]
    s = cs[r1, c1] - cs[r0, c1] - cs[r1, c0] + cs[r0, c0]
    n = cn[r1, c1] - cn[r0, c1] - cn[r1, c0] + cn[r0, c0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan).astype("float32")


def read(path: Path, grid: Grid, min_quality: float = 20.0) -> np.ndarray:
    """Rain rate in mm/h on `grid` (NaN where the radar has no usable data)."""
    import h5py

    with h5py.File(path, "r") as f:
        w = f["where"].attrs
        projdef = w["projdef"].decode() if isinstance(w["projdef"], bytes) else str(w["projdef"])
        raw = f["dataset1/data1/data"][:]
        q = f["dataset1/data1/quality1/data"][:]
        gain = float(f["dataset1/data1/what"].attrs.get("gain", 0.01))
        rows, cols = _edges(projdef, (float(w["UL_lat"]), float(w["UL_lon"])), grid, raw.shape)
    r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
    raw, q = raw[r0:r1, c0:c1], q[r0:r1, c0:c1]
    ok = (raw != NO_DATA) & (q < 254) & (q >= min_quality)
    mm = np.where(raw == NO_RAIN, 0.0, raw * gain)                       # mm in 5 min
    return _block_mean(mm * 12.0, ok, rows - r0, cols - c0)


class AntillesArchive:
    """Frames from the archive, chained back from the newest at the
    nowcast's step (5-min frames, 10-min steps: every other one)."""

    def __init__(self, root: str | Path, grid: Grid, min_quality: float = 20.0):
        self.root, self.grid, self.min_quality = Path(root), grid, min_quality
        self._read = lru_cache(maxsize=16)(self._read_uncached)

    def _read_uncached(self, path: str) -> np.ndarray:
        return read(Path(path), self.grid, self.min_quality)

    def available(self, start: datetime, end: datetime) -> dict[datetime, Path]:
        out = {}
        day = start.date()
        while day <= end.date():
            d = self.root / f"{day:%Y/%m/%d}"
            if d.is_dir():
                for p in d.glob(f"{PREFIX}*.h5"):
                    t = frame_time(p)
                    if t is not None and start <= t <= end:
                        out[t] = p
            day += timedelta(days=1)
        return out

    def frames(self, start: datetime, end: datetime, step_minutes: int) -> list[tuple[datetime, np.ndarray]]:
        have = self.available(start, end)
        if not have:
            return []
        t = max(have)
        chain = []
        while t >= start and t in have:
            chain.append(t)
            t -= timedelta(minutes=step_minutes)
        out = []
        for t in reversed(chain):
            try:
                out.append((t, self._read(str(have[t]))))
            except Exception as e:   # one bad file ends the chain there, never the cycle
                log.warning("Antilles radar frame %s unreadable: %s", have[t].name, e)
                out = []
        return out
