"""Record cut-down GOES files of the domain as offline test fixtures."""

from __future__ import annotations

from datetime import datetime, timedelta  # noqa: F401
from pathlib import Path

import h5py

from nevis_forecast.config import Settings

from .geo import Grid
from .source import RangeFile, S3Source, read_cmi
from .tiles import write_fixture


def record(settings: Settings, start: datetime, frames: int, out: Path, margin: int = 4):
    g = settings.goes
    grid = Grid(g.domain.lat_min, g.domain.lat_max, g.domain.lon_min, g.domain.lon_max, g.domain.step_deg)
    src = S3Source(g.bucket_url, g.product, g.band)
    refs = src.list_frames(start, start + timedelta(minutes=10 * frames - 1))
    for ref in refs[:frames]:
        with RangeFile(src.c, f"{src.bucket_url}/{ref.key}", ref.size) as f:
            fr = read_cmi(f, ref, grid, lambda: f.bytes)
            with h5py.File(f, "r") as h:
                (r0, r1), (c0, c1) = fr.meta["rows"], fr.meta["cols"]
                p = write_fixture(h, ref, max(r0 - margin, 0), r1 + margin, max(c0 - margin, 0), c1 + margin, out)
        yield p, p.stat().st_size
