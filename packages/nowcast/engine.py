"""The 0–3.5 h nowcast: motion from IR, rain proxy advected forward as an
ensemble, reduced to the points we care about.

Motion is estimated on the brightness-temperature field, not on the rain
proxy: cloud has texture everywhere, rain is mostly zeros, and optical flow
on mostly-zeros is ill-posed. The proxy is then moved with that motion.

Ensemble:
  * STEPS (pysteps) when enough of the domain has rain proxy for its
    statistics to mean anything — growth/decay plus motion perturbations;
  * otherwise an advection ensemble: the same field moved with randomly
    perturbed motion, so position error grows with lead time;
  * nothing cold in the domain at all → "dry": every member zero. Said
    plainly, because warm showers are invisible to the proxy (see proxy.py).

The horizon is 3.5 h, not 3 h, so a run issued up to 30 min before the hour
still covers the whole of the next three clock hours that verification
scores.
"""

from __future__ import annotations

import contextlib
import io
import logging
import math
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
from nevis_forecast.goes.geo import Grid

from nevis_forecast.config import NowcastParams

from .proxy import rain_rate

log = logging.getLogger(__name__)

ENGINE_VERSION = "nowcast-v2"


@dataclass
class NowcastResult:
    issued_at: datetime
    frame_time: datetime | None
    status: str                 # ok | dry | stale | insufficient
    method: str | None
    n_frames: int
    step_minutes: int
    valid_end: list[datetime] = field(default_factory=list)
    # point name → (members × steps) rain in mm per step: the forecast,
    # satellite plus the warm-shower layers when they ran
    points: dict[str, np.ndarray] = field(default_factory=dict)
    # the satellite (cold-top) part alone, kept so scores can show what the
    # other layers add; empty when no layer ran (then it equals `points`)
    sat_points: dict[str, np.ndarray] = field(default_factory=dict)
    layers: dict = field(default_factory=dict)
    # Variants scored beside this run but not published: name →
    # (valid_end, point name → members × steps mm). Stored as "<point>|<name>".
    variants: dict = field(default_factory=dict)
    # synthetic radar: (members × steps × rows × cols) rain in mm per step on
    # the radar grid; satellite part from compute(), layers added by the job
    # adopted calibration per window (hours → {a, b}); empty until the gate opens
    calibration: dict = field(default_factory=dict)
    radar: np.ndarray | None = None
    radar_grid: Grid | None = None
    motion: dict = field(default_factory=dict)
    velocity: np.ndarray | None = None      # (2, H, W) px/step; u east, v south (row) positive
    wet_fraction: float | None = None
    detail: str = ""
    proxy_version: str = ""
    engine_version: str = ENGINE_VERSION

    @property
    def current(self) -> bool:
        return self.status in ("ok", "dry")

    def window(self, point: str, start: datetime, hours: float, threshold_mm: float,
               satellite_only: bool = False) -> dict | None:
        pts = self.sat_points if satellite_only and self.sat_points else self.points
        return window_stats(self.valid_end, pts.get(point), self.step_minutes, start, hours, threshold_mm)


def window_stats(valid_end, members: np.ndarray | None, step_minutes: int, start: datetime, hours: float,
                 threshold_mm: float) -> dict | None:
    """Ensemble probability and amount for rain in (start, start + hours].
    None when the run does not cover the window."""
    if members is None or not len(valid_end):
        return None
    step = step_minutes * 60
    ve = np.array([v.timestamp() for v in valid_end])
    t0 = start.timestamp()
    t1 = t0 + hours * 3600
    # Step i covers (ve_i - step, ve_i]; it counts toward the window when its
    # midpoint falls inside (t0, t1]. Error at each end is at most half a step.
    if ve[0] - step > t0 + step / 2 or ve[-1] < t1 - step / 2:
        return None
    mid = ve - step / 2
    sel = (mid > t0) & (mid <= t1)
    if not sel.any():
        return None
    acc = np.asarray(members)[:, sel].sum(axis=1)
    return {
        "prob": float((acc > threshold_mm).mean()),
        "mean_mm": float(acc.mean()),
        "p10_mm": float(np.percentile(acc, 10)),
        "p90_mm": float(np.percentile(acc, 90)),
    }


def _quiet():
    """pysteps prints progress to stdout on every call."""
    out = contextlib.ExitStack()
    out.enter_context(contextlib.redirect_stdout(io.StringIO()))
    out.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return out


def _fill(tb: np.ndarray) -> np.ndarray:
    if np.isfinite(tb).all():
        return tb
    from scipy.ndimage import distance_transform_edt

    idx = distance_transform_edt(~np.isfinite(tb), return_distances=False, return_indices=True)
    return tb[tuple(idx)]


def select_sequence(frames: list[tuple[datetime, np.ndarray]], p: NowcastParams) -> list[tuple[datetime, np.ndarray]]:
    """The newest run of consecutive, usable frames (newest last)."""
    good = [(t, tb) for t, tb in sorted(frames, key=lambda x: x[0])
            if np.isfinite(tb).mean() >= p.min_valid_fraction]
    seq: list[tuple[datetime, np.ndarray]] = []
    for t, tb in reversed(good):
        if seq and (seq[-1][0] - t) > timedelta(minutes=p.max_frame_gap_minutes):
            break
        if seq and (seq[-1][0] - t) < timedelta(minutes=p.step_minutes / 2):
            continue  # duplicate time
        seq.append((t, tb))
        if len(seq) == p.motion_frames:
            break
    return list(reversed(seq))


def motion_summary(V: np.ndarray, grid: Grid, step_minutes: int) -> dict:
    u = float(np.nanmedian(V[0]))
    v = float(np.nanmedian(V[1]))
    k = grid.km_per_pixel * 60 / step_minutes
    east, north = u * k, -v * k
    speed = math.hypot(east, north)
    # Direction the weather comes FROM, like wind.
    frm = (math.degrees(math.atan2(-east, -north)) + 360) % 360 if speed > 0 else None
    return {"speed_kmh": round(speed, 1), "from_deg": None if frm is None else round(frm),
            "east_kmh": round(east, 1), "north_kmh": round(north, 1)}


def sample_grid(field_fc: np.ndarray, grid: Grid, target: Grid) -> np.ndarray:
    """Bilinear sample of (..., H, W) fields at every cell of `target`."""
    la, lo = np.meshgrid(target.lats, target.lons, indexing="ij")
    r = (grid.lat_max - la) / grid.step_deg
    c = (lo - grid.lon_min) / grid.step_deg
    H, W = field_fc.shape[-2:]
    r = np.clip(r, 0, H - 1.001)
    c = np.clip(c, 0, W - 1.001)
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    fr, fc_ = r - r0, c - c0
    f = np.nan_to_num(field_fc)
    return ((1 - fr) * (1 - fc_) * f[..., r0, c0] + (1 - fr) * fc_ * f[..., r0, c0 + 1]
            + fr * (1 - fc_) * f[..., r0 + 1, c0] + fr * fc_ * f[..., r0 + 1, c0 + 1]).astype("float32")


def compute(frames: list[tuple[datetime, np.ndarray]], grid: Grid, points: dict[str, tuple[float, float]],
            p: NowcastParams, now: datetime, seed: int | None = None,
            radar_grid: Grid | None = None, frames_are_rain: bool = False) -> NowcastResult:
    """`frames` are IR brightness temperature (GOES, through the proxy), or
    with `frames_are_rain` measured rain rate in mm/h (MRMS radar)."""
    res = NowcastResult(issued_at=now, frame_time=None, status="insufficient", method=None, n_frames=0,
                        step_minutes=p.step_minutes, proxy_version=p.proxy.version)
    if not frames:
        res.detail = "no satellite frames"
        return res
    newest = max(t for t, _ in frames)
    res.frame_time = newest
    age = (now - newest).total_seconds() / 60
    if age > p.max_frame_age_minutes:
        res.status = "stale"
        res.detail = f"newest frame is {age:.0f} min old (limit {p.max_frame_age_minutes:.0f})"
        return res
    seq = select_sequence(frames, p)
    res.n_frames = len(seq)
    if len(seq) < p.motion_frames:
        res.detail = f"{len(seq)} consecutive usable frames, need {p.motion_frames}"
        return res
    res.frame_time = seq[-1][0]

    for name, (lat, lon) in points.items():
        if not grid.contains(lat, lon):
            raise ValueError(f"point {name} ({lat}, {lon}) is outside the nowcast domain")

    if frames_are_rain:
        rates = np.stack([np.nan_to_num(x, nan=0.0) for _, x in seq]).astype("float64")
        tb = None
    else:
        tb = np.stack([_fill(x) for _, x in seq])
        rates = rain_rate(tb, p.proxy)
    n_steps = p.horizon_minutes // p.step_minutes
    res.valid_end = [res.frame_time + timedelta(minutes=p.step_minutes * (i + 1)) for i in range(n_steps)]
    res.wet_fraction = float((rates[-1] >= p.wet_rate_mm_h).mean())

    from pysteps import motion as ps_motion

    with _quiet():
        if frames_are_rain:
            # Radar: track the rain itself, in dB (pysteps' standard input).
            from pysteps.utils import transformation

            rdb = transformation.dB_transform(rates, threshold=p.wet_rate_mm_h, zerovalue=-15.0)[0]
            V = ps_motion.get_method("vet")(np.nan_to_num(rdb, nan=-15.0))
        else:
            V = ps_motion.get_method("vet")(-tb)
    res.velocity = V.astype("float32")
    res.motion = motion_summary(V, grid, p.step_minutes)
    # Radar motion is tracked on the rain itself: with almost none in the
    # domain the tracker returns noise (108 km/h on a near-dry 2026-11-14).
    # IR has cloud texture everywhere, so its motion always stands.
    wet_now = float((rates[-1] >= p.wet_rate_mm_h).mean())
    res.motion["reliable"] = (not frames_are_rain) or wet_now >= p.radar_min_motion_wet_fraction

    rng = np.random.default_rng(seed if seed is not None else int(res.frame_time.timestamp()) // 60)
    masks = {n: grid.disk_mask(lat, lon, p.point_radius_km) for n, (lat, lon) in points.items()}

    if res.wet_fraction == 0.0:
        res.status, res.method = "dry", "none"
        res.detail = ("no rain on radar anywhere in the domain" if frames_are_rain
                      else "no cloud top cold enough for the IR proxy anywhere in the domain")
        res.points = {n: np.zeros((p.members, n_steps), dtype="float32") for n in points}
        if radar_grid is not None:
            res.radar_grid = radar_grid
            res.radar = np.zeros((p.members, n_steps) + radar_grid.shape, dtype="float32")
        return res

    field_fc = None
    if res.wet_fraction >= p.steps_min_wet_fraction:
        try:
            field_fc = _steps(rates, V, n_steps, p, grid, int(rng.integers(0, 2**31 - 1)))
            res.method = "steps"
        except Exception as e:  # pysteps can refuse a field; fall back, never fail the run
            log.warning("STEPS failed (%s); using the advection ensemble", e)
            res.detail = f"STEPS failed: {e}"
    if field_fc is None:
        field_fc = _advection_ensemble(rates[-1], V, n_steps, p, rng)
        res.method = "advection_ensemble"

    dt_h = p.step_minutes / 60
    if radar_grid is not None:
        res.radar_grid = radar_grid
        res.radar = sample_grid(field_fc, grid, radar_grid) * dt_h
    res.points = {
        n: (np.nan_to_num(field_fc[:, :, m].mean(axis=2)) * dt_h).astype("float32")
        for n, m in masks.items()
    }
    res.status = "ok"
    return res


def _steps(rates: np.ndarray, V: np.ndarray, n_steps: int, p: NowcastParams, grid: Grid, seed: int) -> np.ndarray:
    from pysteps import nowcasts
    from pysteps.utils import transformation

    with _quiet():
        rdb, meta = transformation.dB_transform(rates, threshold=p.wet_rate_mm_h, zerovalue=-15.0)
        fc = nowcasts.get_method("steps")(
            rdb, V, n_steps, n_ens_members=p.members, n_cascade_levels=6,
            precip_thr=meta["threshold"], kmperpixel=grid.km_per_pixel, timestep=p.step_minutes,
            noise_method="nonparametric", vel_pert_method="bps", mask_method="incremental",
            seed=seed, num_workers=1, measure_time=False,
        )
        # float32 from here, and in place: at Beach (20 members x 21 steps x
        # 200 x 260) each float64 copy of the ensemble is ~175 MB.
        fc = transformation.dB_transform(fc.astype(np.float32), threshold=-10.0, inverse=True)[0]
    np.nan_to_num(fc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return np.minimum(fc, np.float32(p.proxy.cap_mm_h), out=fc)


def _advection_ensemble(rate: np.ndarray, V: np.ndarray, n_steps: int, p: NowcastParams,
                        rng: np.random.Generator) -> np.ndarray:
    from pysteps.extrapolation import semilagrangian

    speed = float(np.hypot(np.nanmedian(V[0]), np.nanmedian(V[1])))
    sd = max(p.motion_perturbation * speed, p.motion_perturbation_floor_px)
    out = np.empty((p.members, n_steps) + rate.shape, dtype="float32")
    with _quiet():
        for m in range(p.members):
            dv = rng.normal(0, sd, size=2) if m else np.zeros(2)  # member 0 = unperturbed
            Vm = V + dv[:, None, None]
            out[m] = semilagrangian.extrapolate(rate, Vm, n_steps, outval=0.0)
    return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
