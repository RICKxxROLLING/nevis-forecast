"""Domain tiles on disk, and recording small GOES-format fixtures.

Tiles are the resampled brightness temperature for the domain, one
compressed file (~40 KB) per frame, kept 14 days (plan §10). They are the
nowcast's rolling buffer across restarts and the web page's satellite loop.
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np

from .geo import Grid
from .source import FrameRef

log = logging.getLogger(__name__)


class TileStore:
    """`prefix` "tb" holds IR brightness temperature in centi-kelvin; "vis"
    holds visible reflectance in units of 1e-4. Both share the day folders,
    so pruning treats them alike."""

    def __init__(self, root: str | Path, prefix: str = "tb"):
        self.root = Path(root)
        self.prefix = prefix
        self.scale = 100.0 if prefix == "tb" else 10000.0

    def path_for(self, t: datetime) -> Path:
        return self.root / f"{t:%Y%m%d}" / f"{self.prefix}_{t:%Y%m%dT%H%M%S}Z.npz"

    def save(self, frame_time: datetime, tb: np.ndarray, grid: Grid, ref: FrameRef) -> Path:
        p = self.path_for(frame_time)
        p.parent.mkdir(parents=True, exist_ok=True)
        # int16 at a fixed scale: exact to 0.01 K (or 1e-4 reflectance), half
        # the size of float32.
        ck = np.where(np.isfinite(tb), np.round(np.clip(tb * self.scale, -1, 32767)), -1).astype("int16")
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, tb_ck=ck, scale=np.array(self.scale), time=np.array(frame_time.isoformat()),
                            scan_start=np.array(ref.scan_start.isoformat()), key=np.array(ref.key),
                            grid=np.array([grid.lat_min, grid.lat_max, grid.lon_min, grid.lon_max, grid.step_deg]))
        tmp.replace(p)
        return p

    @staticmethod
    def load(p: Path) -> tuple[datetime, np.ndarray]:
        with np.load(p) as z:
            t = datetime.fromisoformat(str(z["time"]))
            ck = z["tb_ck"]
            scale = float(z["scale"]) if "scale" in z.files else 100.0
        tb = np.where(ck < 0, np.nan, ck.astype("float32") / scale)
        return t, tb

    def recent(self, since: datetime, until: datetime | None = None) -> list[tuple[datetime, np.ndarray]]:
        until = until or datetime.now(timezone.utc)
        out = []
        day = since.date()
        while day <= until.date():
            d = self.root / f"{day:%Y%m%d}"
            if d.is_dir():
                for p in sorted(d.glob(f"{self.prefix}_*.npz")):
                    try:
                        t, tb = self.load(p)
                    except Exception as e:  # a half-written or corrupt tile is skipped, not fatal
                        log.warning("unreadable tile %s: %s", p, e)
                        continue
                    if since <= t <= until:
                        out.append((t, tb))
            day += timedelta(days=1)
        return sorted(out, key=lambda x: x[0])

    def latest_time(self) -> datetime | None:
        days = sorted((d for d in self.root.glob("2*") if d.is_dir()), reverse=True) if self.root.exists() else []
        for d in days:
            files = sorted(d.glob(f"{self.prefix}_*.npz"))
            if files:
                stem = files[-1].stem[len(self.prefix) + 1:]
                return datetime.strptime(stem, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        return None

    def motion(self) -> dict | None:
        return load_motion(self.root)

    def radar(self) -> dict | None:
        return load_radar(self.root)

    def prune(self, keep_days: float, now: datetime | None = None) -> int:
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=keep_days)
        removed = 0
        if not self.root.exists():
            return 0
        for d in self.root.glob("2*"):
            if not d.is_dir():
                continue
            try:
                day = datetime.strptime(d.name, "%Y%m%d").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if day + timedelta(days=1) < cutoff:
                removed += len(list(d.glob("*.npz")))
                shutil.rmtree(d)
        return removed


def write_fixture(src_h5: h5py.File, ref: FrameRef, row0: int, row1: int, col0: int, col1: int, out_dir: Path) -> Path:
    """Write a GOES-format file holding only rows/cols of the original, with
    x/y offsets shifted so geolocation is unchanged. `read_cmi` reads it by
    exactly the same path as a full-disk file."""
    out = out_dir / Path(ref.key).name
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as o:
        for k, v in src_h5.attrs.items():
            o.attrs[k] = v
        p = o.create_dataset("goes_imager_projection", data=np.int32(-2147483647))
        for k, v in src_h5["goes_imager_projection"].attrs.items():
            p.attrs[k] = v
        for name, lo, hi in (("x", col0, col1), ("y", row0, row1)):
            s = src_h5[name]
            d = o.create_dataset(name, data=s[lo:hi])
            for k, v in s.attrs.items():
                if k in ("scale_factor", "add_offset", "units", "long_name"):
                    d.attrs[k] = v
            # Keep absolute angles identical: new index 0 is old index lo.
            sf = float(np.ravel(s.attrs["scale_factor"])[0])
            d.attrs["add_offset"] = np.array([float(np.ravel(s.attrs["add_offset"])[0]) + lo * sf], dtype="float32")
        for name in ("CMI", "DQF"):
            if name not in src_h5:
                continue
            s = src_h5[name]
            d = o.create_dataset(name, data=s[row0:row1, col0:col1], compression="gzip", compression_opts=6)
            for k, v in s.attrs.items():
                if k in ("scale_factor", "add_offset", "_FillValue", "units", "long_name"):
                    d.attrs[k] = v
    return out


def load_radar(root: str | Path) -> dict | None:
    """The latest synthetic radar, as `NowcastJob._save_radar` wrote it."""
    p = Path(root) / "radar_latest.npz"
    try:
        with np.load(p) as z:
            return {"prob": z["prob"].astype("float32") / 200, "rate": z["rate_cmh"].astype("float32") / 100,
                    "valid_end": [datetime.fromisoformat(str(v)) for v in z["valid_end"]],
                    "issued_at": datetime.fromisoformat(str(z["issued_at"])), "status": str(z["status"]),
                    "grid": [float(x) for x in z["grid"]], "step_minutes": int(z["step_minutes"]),
                    "layered": bool(z["layered"]),
                    # Hybrid map (Météo-France radar): measured frames before the forecast.
                    "source": str(z["source"]) if "source" in z.files else "satellite",
                    "observed": ([{"t": datetime.fromisoformat(str(t)),
                                   "rate": np.where(o == 65535, np.nan, o.astype("float32") / 100)}
                                  for t, o in zip(z["obs_time"], z["obs_rate_cmh"])]
                                 if "obs_time" in z.files else [])}
    except (OSError, KeyError, ValueError):
        return None


def load_motion(root: str | Path) -> dict | None:
    """The latest nowcast's motion field, as `NowcastJob` saved it."""
    p = Path(root) / "motion_latest.npz"
    try:
        with np.load(p) as z:
            return {"velocity": z["velocity"], "frame_time": datetime.fromisoformat(str(z["frame_time"])),
                    "step_minutes": int(z["step_minutes"]),
                    "reliable": bool(z["reliable"]) if "reliable" in z.files else True}
    except (OSError, KeyError, ValueError):
        return None
