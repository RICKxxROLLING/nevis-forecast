"""Upwind-radar test, step 1a. READ-ONLY on the archive.

Runs inside the live nevis container (it has h5py, pyproj and the archive):
    python - < extract_radar.py > radar_cells.npz      (binary on stdout)
Every 10-minute Antilles mosaic since 30 Nov becomes the mean rain rate on
0.1 degree cells, 15.5-18.5 N, 64-58 W. No house position is used.
"""
import io, multiprocessing as mp, os, sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("RADAR_ROOT", "/data/mfradar"))
START = datetime(2026, 11, 30, tzinfo=timezone.utc)
LAT_E = np.round(np.arange(18.5, 15.499, -0.1), 3)      # cell edges, north to south
LON_E = np.round(np.arange(-64.0, -57.999, 0.1), 3)     # west to east
MINQ = 20


def one(p):
    try:
        import h5py, pyproj
        with h5py.File(p, "r") as f:
            w = f["where"].attrs
            pd_ = w["projdef"]
            P = pyproj.Proj(pd_.decode() if isinstance(pd_, bytes) else str(pd_))
            x0, y0 = P(float(w["UL_lon"]), float(w["UL_lat"]))
            H, W = f["dataset1/data1/data"].shape
            cols = np.clip(np.round((np.array([P(lo, 15.0)[0] for lo in LON_E]) - x0) / 500).astype(int), 0, W)
            rows = np.clip(np.round((y0 - np.array([P(-62.0, la)[1] for la in LAT_E])) / 500).astype(int), 0, H)
            s = np.s_[rows[0]:rows[-1], cols[0]:cols[-1]]
            raw = f["dataset1/data1/data"][s]
            q = f["dataset1/data1/quality1/data"][s]
            gain = float(f["dataset1/data1/what"].attrs.get("gain", 0.01))
        ok = (raw != 65535) & (q < 254) & (q >= MINQ)
        rate = np.where(raw == 65534, 0.0, raw * gain) * 12.0
        r, c = rows - rows[0], cols - cols[0]

        def block(a):
            cs = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
            cs[1:, 1:] = a.astype("float64").cumsum(0).cumsum(1)
            return cs[r[1:, None], c[None, 1:]] - cs[r[:-1, None], c[None, 1:]] - cs[r[1:, None], c[None, :-1]] + cs[r[:-1, None], c[None, :-1]]
        n = block(ok); size = np.outer(np.diff(r), np.diff(c))
        with np.errstate(all="ignore"):
            m = np.where(n >= 0.25 * size, block(np.where(ok, rate, 0)) / n, np.nan)
            wet = np.where(n >= 0.25 * size, block(ok & (rate >= 0.2)) / n, np.nan)
        return m.astype("float32"), wet.astype("float32"), None
    except Exception as e:
        return None, None, f"{Path(p).name}: {type(e).__name__} {e}"


def main():
    files = []
    for p in sorted(ROOT.glob("2026/*/*/LAME_D_EAU_500_*.h5")) + sorted(ROOT.glob("2027/*/*/LAME_D_EAU_500_*.h5")):
        t = datetime.strptime(p.stem.rsplit("_", 1)[1], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        if t >= START and t.minute % 10 == 0:
            files.append((t, str(p)))
    print(len(files), "frames", file=sys.stderr)
    T, M, WET, bad = [], [], [], []
    with ProcessPoolExecutor(2, mp_context=mp.get_context("fork")) as ex:
        for (t, _), (m, w, err) in zip(files, ex.map(one, [f for _, f in files], chunksize=20)):
            if err:
                bad.append(err)
            else:
                T.append(int(t.timestamp())); M.append(m); WET.append(w)
    print("kept", len(T), "unreadable", len(bad), bad[:5], file=sys.stderr)
    b = io.BytesIO()
    np.savez_compressed(b, t=np.array(T), rate=np.array(M), wet=np.array(WET), lat_e=LAT_E, lon_e=LON_E)
    sys.stdout.buffer.write(b.getvalue())


if __name__ == "__main__":
    os.nice(15)
    main()
