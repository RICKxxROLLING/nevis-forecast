"""Our 1 km model's rain maps against Météo-France's radar, hour by hour.

Truth: the Antilles radar mosaic (Le Moule + Diamant) archived every 5 min
by `obs.mfradar`. Its twelve 5-minute accumulations ending at each hour are
summed onto the model map's own 0.01° grid; pixels below `min_quality` or
out of range are left out of every score. An hour with fewer than 11 of its
12 frames is not scored.

Scores, per area, model and lead band (the first 6 h are spin-up and skipped):

  FSS      fractions skill score: for windows of 1, 5, 11 and 21 km, how
           well the share of rainy area in each window matches. A shower 2 km
           off scores well at 5 km and badly at 1 km instead of being
           punished twice. "Useful" = FSS ≥ 0.5 + f/2 (f = rainy fraction).
  bias     rainy area forecast ÷ rainy area seen (1 = right size).
  height   mean rain per hour by terrain band (sea, 0–200, 200–500,
           500–1000, > 1000 m): does the model build rain up on high ground
           as much as the radar shows?
  diurnal  mean rain over land by local 3-hour block.

Areas: Nevis (PEAK's own map, `wrf_field`) and Guadeloupe (the downscale
grid and the same night's 3 km, `wrf_verify_field`). Verification only.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from nevis_forecast.goes.geo import Grid

log = logging.getLogger(__name__)

THRESHOLDS_MM = (0.5, 2.0, 5.0)        # rain in the hour
SCALES_KM = (1, 5, 11, 21)             # window sides; 0.01° ≈ 1.06 km here
BANDS = (("sea", None, None), ("0–200 m", 0, 200), ("200–500 m", 200, 500), ("500–1000 m", 500, 1000),
         ("over 1000 m", 1000, None))
LEADS = {"day 1 (6–30 h)": (6, 30), "day 2 (30–54 h)": (30, 54)}
SPINUP_H = 6
NO_DATA = 65535


@dataclass
class FieldRun:
    """One cycle's hourly rain map (as stored in wrf_field / wrf_verify_field)."""
    area: str
    model: str
    cycle: datetime
    issued_at: datetime
    valid_end: list[datetime]
    rain: np.ndarray            # hours × rows × cols, mm in the hour ending at valid_end
    terrain: np.ndarray         # rows × cols, m
    land: np.ndarray            # rows × cols, bool
    bounds: dict
    step: float

    @property
    def grid(self) -> Grid:
        b = self.bounds
        return Grid(b["lat_min"], b["lat_max"], b["lon_min"], b["lon_max"], self.step)


def point_rain(f: FieldRun, lat: float, lon: float) -> np.ndarray | None:
    """Hourly rain (mm, one value per `f.valid_end`) at a point, bilinear in
    the map's 0.01° grid; None when the point is off the map."""
    # Rounded so a point on the map's edge is not lost to float error.
    y = round((f.bounds["lat_max"] - lat) / f.step, 6)
    x = round((lon - f.bounds["lon_min"]) / f.step, 6)
    n, m = f.rain.shape[1:]
    if not (0 <= y <= n - 1 and 0 <= x <= m - 1):
        return None
    i, j = min(int(y), n - 2), min(int(x), m - 2)
    dy, dx = y - i, x - j
    r = f.rain.astype("float64")
    return ((1 - dy) * (1 - dx) * r[:, i, j] + (1 - dy) * dx * r[:, i, j + 1]
            + dy * (1 - dx) * r[:, i + 1, j] + dy * dx * r[:, i + 1, j + 1])


def field_from_row(area: str, row: dict) -> FieldRun:
    from nevis_forecast.wrf.post import decode_rain

    n, m = row["shape"]
    t = row["valid_end"]
    rain = decode_rain(np.frombuffer(gzip.decompress(row["rain_u8"]), dtype="uint8").reshape(len(t), n, m))
    terr = np.frombuffer(gzip.decompress(row["terrain_gz"]), dtype="float32").reshape(n, m)
    land = np.unpackbits(np.frombuffer(gzip.decompress(row["land_gz"]), dtype="uint8"))[: n * m].reshape(n, m)
    return FieldRun(area, row["model"], row["cycle"], row["issued_at"], list(t), rain, terr, land.astype(bool),
                    row["bounds"], float(row["step_deg"]))


# --- radar, hourly, on a model grid ---------------------------------------------------

def _grid_key(g: Grid) -> str:
    return hashlib.sha1(f"{g.lat_min:.4f},{g.lat_max:.4f},{g.lon_min:.4f},{g.lon_max:.4f},{g.step_deg:.4f}"
                        .encode()).hexdigest()[:10]


class RadarHours:
    """Hourly radar rain on a grid, from the 5-min archive, cached per hour
    (only once the hour is complete) when `cache_dir` is writable."""

    def __init__(self, archive: str | Path, cache_dir: str | Path | None = None, min_quality: float = 40.0):
        self.archive = Path(archive)
        self.cache = Path(cache_dir) if cache_dir else None
        self.min_quality = min_quality

    def _cache_path(self, g: Grid, t: datetime) -> Path | None:
        return None if self.cache is None else self.cache / _grid_key(g) / f"{t:%Y%m%d%H}.npz"

    def hour(self, g: Grid, t_end: datetime, now: datetime | None = None) -> np.ndarray | None:
        """mm in the hour ending at `t_end` (NaN where unusable), or None."""
        cp = self._cache_path(g, t_end)
        if cp is not None and cp.is_file():
            with np.load(cp) as z:
                a = z["mm_cmm"]
                if a.size == 0:
                    return None
                return np.where(a == NO_DATA, np.nan, a.astype("float32") / 100)
        from nevis_forecast.goes.antilles import read
        from nevis_forecast.obs.mfradar import frame_path

        rates, n = None, 0
        for k in range(12):
            t = t_end - timedelta(minutes=5 * k)
            p = frame_path(self.archive, "LAME_D_EAU", 500, t, ".h5")
            if not p.is_file():
                continue
            try:
                r = read(p, g, self.min_quality)
            except Exception as e:
                log.warning("radar frame %s unreadable: %s", p.name, e)
                continue
            rates = r if rates is None else rates + r          # NaN anywhere stays NaN
            n += 1
        out = None if n < 11 else (rates / n).astype("float32")  # mean rate (mm/h) = mm in the hour
        complete = now is None or (now - t_end) > timedelta(minutes=15)
        if cp is not None and complete:
            try:
                cp.parent.mkdir(parents=True, exist_ok=True)
                enc = (np.zeros(0, "uint16") if out is None
                       else np.where(np.isfinite(out), np.round(np.clip(out, 0, 600) * 100), NO_DATA).astype("uint16"))
                np.savez_compressed(cp, mm_cmm=enc)
            except OSError:
                pass                                            # read-only (the web container)
        return out


# --- scores -----------------------------------------------------------------------------

def _box(a: np.ndarray, n: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter

    return uniform_filter(a.astype("float64"), size=n, mode="constant", cval=0.0) * n * n


def fss_parts(fc: np.ndarray, ob: np.ndarray, valid: np.ndarray, thr: float, n: int) -> tuple[float, float]:
    """(Σ(Pf − Po)², Σ(Pf² + Po²)) over windows of n × n pixels, using only
    valid pixels (fractions are of the valid pixels in each window)."""
    v = valid.astype("float64")
    cnt = _box(v, n)
    ok = cnt >= 0.5 * n * n
    pf = np.where(ok, _box((fc >= thr) & valid, n) / np.maximum(cnt, 1), 0.0)
    po = np.where(ok, _box((ob >= thr) & valid, n) / np.maximum(cnt, 1), 0.0)
    return float(((pf - po) ** 2)[ok].sum()), float((pf ** 2 + po ** 2)[ok].sum())


def classify(fc: np.ndarray, ob: np.ndarray, thr: float) -> np.ndarray:
    """Per pixel: 0 dry in both, 1 hit, 2 miss (radar only), 3 false alarm
    (forecast only), 255 no usable radar."""
    f, o = fc >= thr, ob >= thr
    out = np.zeros(fc.shape, "uint8")
    out[f & o], out[~f & o], out[f & ~o] = 1, 2, 3
    out[~np.isfinite(ob)] = 255
    return out


def scale_px(km: float, step_deg: float, lat: float) -> int:
    px_km = step_deg * 111.2 * math.sqrt(math.cos(math.radians(lat)))
    n = max(1, int(round(km / px_km)))
    return n if n % 2 else n + 1


class Accum:
    """Running sums for one (area, model, lead band)."""

    def __init__(self):
        self.n_hours = self.n_wet = 0
        self.fss = {(t, s): [0.0, 0.0] for t in THRESHOLDS_MM for s in SCALES_KM}
        self.area = {t: [0, 0, 0] for t in THRESHOLDS_MM}          # forecast-wet, seen-wet, hits (pixels)
        self.base = {t: [0, 0] for t in THRESHOLDS_MM}             # seen-wet pixels, valid pixels
        self.band = {b[0]: [0.0, 0.0, 0] for b in BANDS}            # Σ forecast, Σ seen, pixel-hours
        self.diurnal = {k: [0.0, 0.0, 0] for k in range(8)}         # local 3 h blocks over land

    def add(self, fc, ob, f: FieldRun, t: datetime, tz_offset_h: float):
        valid = np.isfinite(ob)
        if valid.mean() < 0.3:
            return False
        ob0 = np.where(valid, ob, 0.0)
        self.n_hours += 1
        if (ob0[valid] >= THRESHOLDS_MM[0]).mean() >= 0.01:
            self.n_wet += 1
        lat = (f.bounds["lat_min"] + f.bounds["lat_max"]) / 2
        for thr in THRESHOLDS_MM:
            for s in SCALES_KM:
                a, b = fss_parts(fc, ob0, valid, thr, scale_px(s, f.step, lat))
                self.fss[(thr, s)][0] += a
                self.fss[(thr, s)][1] += b
            fw, ow = (fc >= thr) & valid, (ob0 >= thr) & valid
            self.area[thr][0] += int(fw.sum())
            self.area[thr][1] += int(ow.sum())
            self.area[thr][2] += int((fw & ow).sum())
            self.base[thr][0] += int(ow.sum())
            self.base[thr][1] += int(valid.sum())
        for name, lo, hi in BANDS:
            m = valid & (~f.land if name == "sea" else f.land & (f.terrain >= lo) & (f.terrain < (hi or 1e9)))
            if m.any():
                self.band[name][0] += float(fc[m].sum())
                self.band[name][1] += float(ob0[m].sum())
                self.band[name][2] += int(m.sum())
        m = valid & f.land
        if m.any():
            k = int(((t - timedelta(minutes=30)).hour + tz_offset_h) % 24) // 3
            self.diurnal[k][0] += float(fc[m].mean())
            self.diurnal[k][1] += float(ob0[m].mean())
            self.diurnal[k][2] += 1
        return True

    def result(self) -> dict:
        def r(x, d=3):
            return None if x is None or not np.isfinite(x) else round(float(x), d)
        fss = {}
        for thr in THRESHOLDS_MM:
            f0 = self.base[thr][0] / self.base[thr][1] if self.base[thr][1] else None
            useful = None if f0 is None else 0.5 + f0 / 2
            fss[f"{thr:g}"] = {
                "base_rate": r(f0, 4), "useful": r(useful),
                "by_scale": {str(s): r(1 - a / b) if b > 0 else None for s, (a, b) in
                             ((s, self.fss[(thr, s)]) for s in SCALES_KM)},
            }
            ok = [s for s in SCALES_KM if useful is not None and self.fss[(thr, s)][1] > 0
                  and 1 - self.fss[(thr, s)][0] / self.fss[(thr, s)][1] >= useful]
            fss[f"{thr:g}"]["useful_from_km"] = ok[0] if ok else None
            fw, ow, hit = self.area[thr]
            fss[f"{thr:g}"]["area_bias"] = r(fw / ow) if ow else None
            fss[f"{thr:g}"]["pixel_csi"] = r(hit / (fw + ow - hit)) if fw + ow - hit else None
        bands = [{"band": name, "forecast_mm_h": r(fs / n, 3) if n else None, "radar_mm_h": r(os_ / n, 3) if n else None,
                  "ratio": r(fs / os_, 2) if n and os_ > 0 else None, "pixel_hours": n}
                 for name, (fs, os_, n) in self.band.items()]
        diurnal = [{"local_hours": f"{3 * k:02d}–{3 * k + 3:02d}", "forecast_mm_h": r(a / n, 3) if n else None,
                    "radar_mm_h": r(b / n, 3) if n else None, "hours": n} for k, (a, b, n) in self.diurnal.items()]
        return {"hours": self.n_hours, "wet_hours": self.n_wet, "fss": fss, "height": bands, "diurnal": diurnal}


def lead_band(cycle: datetime, t: datetime) -> str | None:
    h = (t - cycle).total_seconds() / 3600
    for name, (a, b) in LEADS.items():
        if a < h <= b:
            return name
    return None


def evaluate(fields: list[FieldRun], radar: RadarHours, now: datetime, tz_offset_h: float = -4.0) -> dict:
    """Scores per area → model → lead band, plus one line per cycle (its
    day-1 FSS at 0.5 mm and 11 km) for the progress timeline."""
    acc: dict[tuple[str, str, str], Accum] = {}
    nights: dict[tuple[str, str], list[dict]] = {}
    for f in sorted(fields, key=lambda x: x.cycle):
        g = f.grid
        if f.rain.shape[1:] != g.shape:
            log.warning("%s %s: map shape %s != grid %s; skipped", f.model, f.cycle, f.rain.shape[1:], g.shape)
            continue
        per = Accum()
        for k, t in enumerate(f.valid_end):
            band = lead_band(f.cycle, t)
            if band is None or t > now - timedelta(minutes=15):
                continue
            ob = radar.hour(g, t, now)
            if ob is None:
                continue
            a = acc.setdefault((f.area, f.model, band), Accum())
            if a.add(f.rain[k], ob, f, t, tz_offset_h) and band.startswith("day 1"):
                per.add(f.rain[k], ob, f, t, tz_offset_h)
        pr = per.result()
        nights.setdefault((f.area, f.model), []).append({
            "cycle": f.cycle.isoformat(), "hours": pr["hours"], "wet_hours": pr["wet_hours"],
            "fss_05_11km": pr["fss"]["0.5"]["by_scale"]["11"], "useful": pr["fss"]["0.5"]["useful"],
            "area_bias_05": pr["fss"]["0.5"]["area_bias"]})
    out: dict = {}
    for (area, model, band), a in acc.items():
        out.setdefault(area, {}).setdefault(model, {"leads": {}})["leads"][band] = a.result()
    for (area, model), rows in nights.items():
        out.setdefault(area, {}).setdefault(model, {"leads": {}})["nights"] = rows
    return out


def hour_detail(f: FieldRun, k: int, radar: RadarHours, now: datetime) -> dict:
    """One hour for the page: both maps and their scores."""
    g = f.grid
    ob = radar.hour(g, f.valid_end[k], now)
    out = {"t": f.valid_end[k].isoformat(), "lead_h": round((f.valid_end[k] - f.cycle).total_seconds() / 3600),
           "forecast_mm": f.rain[k], "radar_mm": ob}
    if ob is not None:
        valid = np.isfinite(ob)
        ob0 = np.where(valid, ob, 0.0)
        lat = (f.bounds["lat_min"] + f.bounds["lat_max"]) / 2
        out["valid_fraction"] = round(float(valid.mean()), 3)
        out["fss"] = {}
        for thr in THRESHOLDS_MM:
            row = {}
            for s in SCALES_KM:
                a, b = fss_parts(f.rain[k], ob0, valid, thr, scale_px(s, f.step, lat))
                row[str(s)] = None if b <= 0 else round(1 - a / b, 3)
            fw, ow = (f.rain[k] >= thr) & valid, (ob0 >= thr) & valid
            out["fss"][f"{thr:g}"] = {"by_scale": row, "forecast_px": int(fw.sum()), "radar_px": int(ow.sum()),
                                     "hits": int((fw & ow).sum()),
                                     "useful": round(0.5 + float(ow.sum()) / max(int(valid.sum()), 1) / 2, 3)}
    return out


def utc(dt) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
