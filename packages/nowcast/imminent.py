"""Rain in the next few minutes at the house, for phone alerts.

Every couple of minutes, independent of the 10-minute nowcast:

  radar      (radar sites) the newest radar frame, carried along the tracked
             motion minute by minute. Each member gets its own speed,
             direction and position error, so the chance reflects how sure
             the track is.
  satellite  (Nevis) the last satellite nowcast's members at the house. Its
             frames are ~15–25 min old by the time they are used and it
             cannot see most warm showers, so on its own it is weak here.
             Its model background ("a showery hour") counts only when a
             station is wet or the cloud tops themselves show a shower.
  stations   showers falling on a nearby gauge now, carried downwind (the
             station nearcast, re-run on the newest readings at 1-minute steps).
  house      the house's own rain-rate sensor: raining now → certain.

Each layer gives, per member, the minute rain first reaches the house (inf
when not within the horizon). Layers are independent ways of seeing rain,
so a member's arrival is the earliest across layers. The chance of rain
within the window is the share of members arriving inside it. At Nevis,
while Météo-France's radar is current, only the radar and the house count
(`radar_decides`): the satellite and station layers rang mostly for nothing.
They are still worked out, shown and stored, and take over without radar.

The alert (binary_sensor …_rain_soon) has hysteresis and a minimum on-time,
so a chance wobbling around the threshold does not ring the phone twice.
Every check is stored, so the page can say how often an alert was followed
by rain and how much warning there was.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nevis_forecast import units
from nevis_forecast.config import Imminent as ImminentParams
from nevis_forecast.config import Settings
from nevis_forecast.goes.geo import EARTH_KM_PER_DEG, Grid
from nevis_forecast.obs.series import increments
from nevis_forecast.timeutil import utcnow

from . import background as bgmod
from . import nearcast as ncmod

log = logging.getLogger(__name__)


@dataclass
class Soon:
    issued_at: datetime
    status: str                     # ok | partial | unavailable
    prob: float | None = None       # chance of rain within the window
    minutes_until: float | None = None
    raining_now: bool = False
    alert: bool = False
    alert_at: float | None = None   # chance that turns the alert on (None: alert_probability)
    reason: str = ""                # raining now | forecast | ""
    window_minutes: int = 10
    layers: dict = field(default_factory=dict)
    detail: str = ""
    record: dict | None = None      # verify(): how the alerts have done lately

    @property
    def available(self) -> bool:
        return self.status in ("ok", "partial") and self.prob is not None


def pixel_km(grid: Grid, lat: float) -> tuple[float, float]:
    """(east, north) size of one grid pixel in km at `lat`."""
    return grid.step_deg * EARTH_KM_PER_DEG * math.cos(math.radians(lat)), grid.step_deg * EARTH_KM_PER_DEG


def summarise(arrivals: np.ndarray, window: float, horizon: float) -> tuple[float, float | None]:
    """Chance within the window, and the median arrival when rain within the
    horizon is more likely than not."""
    a = np.asarray(arrivals, dtype="float64")
    prob = float((a <= window).mean())
    within = a[a <= horizon]
    minutes = float(np.median(a)) if len(within) * 2 >= len(a) and len(a) else None
    return prob, minutes


# -- layers ---------------------------------------------------------------------


def rain_shift(a: np.ndarray, b: np.ndarray, max_px: int = 12) -> tuple[int, int]:
    """(east, south) whole pixels the rain in `b` has moved from `a`, by
    cross-correlating log rain over the grid (one motion for the area)."""
    a = np.log1p(np.nan_to_num(np.asarray(a, dtype="float64"), nan=0.0))
    b = np.log1p(np.nan_to_num(np.asarray(b, dtype="float64"), nan=0.0))
    a -= a.mean()
    b -= b.mean()
    c = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(b) * np.conj(np.fft.rfft2(a)), s=a.shape))
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    w = c[cy - max_px:cy + max_px + 1, cx - max_px:cx + max_px + 1]
    iy, ix = np.unravel_index(int(np.argmax(w)), w.shape)
    return int(ix) - max_px, int(iy) - max_px


def radar_arrivals(rate: np.ndarray, grid: Grid, frame_time: datetime, now: datetime, house: tuple[float, float],
                   motion_px_per_min: tuple[float, float], p: ImminentParams, rng: np.random.Generator) -> np.ndarray:
    """Minutes from now until the radar rain reaches the house, per member.

    `motion_px_per_min` is (east, south) in pixels a minute (row index grows
    to the south). Looking upstream from the house: the rain that reaches it
    `e` minutes after the frame is at house − motion·e in the frame."""
    from scipy.ndimage import map_coordinates

    m = p.members
    kx, ky = pixel_km(grid, house[0])
    r0, c0 = grid.fractional_index(*house)
    age = max((now - frame_time).total_seconds() / 60, 0.0)
    leads = np.arange(0, p.horizon_minutes + 1, dtype="float64")
    e = age + leads                                                     # minutes after the frame
    speed = np.clip(rng.normal(1.0, p.speed_spread, m), 0.3, 2.0)
    turn = np.radians(rng.normal(0.0, p.direction_spread_deg, m))
    u, v = motion_px_per_min
    uu = speed * (u * np.cos(turn) - v * np.sin(turn))
    vv = speed * (u * np.sin(turn) + v * np.cos(turn))
    z = rng.normal(0.0, 1.0, (m, 2))
    sig_km = p.position_sigma_km + p.position_growth_km_per_min * e      # per lead
    rows = r0 - vv[:, None] * e[None, :] + z[:, :1] * (sig_km / ky)[None, :]
    cols = c0 - uu[:, None] * e[None, :] + z[:, 1:] * (sig_km / kx)[None, :]
    field_ = np.nan_to_num(np.asarray(rate, dtype="float64"), nan=0.0)
    vals = map_coordinates(field_, [rows.ravel(), cols.ravel()], order=1, mode="constant", cval=0.0).reshape(m, -1)
    wet = vals >= p.rain_rate_mm_h
    first = np.where(wet.any(axis=1), wet.argmax(axis=1), -1)
    return np.where(first >= 0, leads[np.maximum(first, 0)], np.inf)


def member_arrivals(valid_end: list[datetime], members: np.ndarray, step_minutes: int, now: datetime,
                    threshold_mm: float, rng: np.random.Generator) -> np.ndarray:
    """Arrival per member from a stepped forecast (members × steps, mm per
    step): the first step ending after now with at least `threshold_mm`, at
    a random minute inside it (the step does not say when within it)."""
    ve = np.array([(v - now).total_seconds() / 60 for v in valid_end])
    mm = np.asarray(members, dtype="float64")
    out = np.full(mm.shape[0], np.inf)
    for k in range(mm.shape[0]):
        for i in np.flatnonzero((ve > 0) & (mm[k] >= threshold_mm)):
            lo = max(ve[i] - step_minutes, 0.0)
            out[k] = lo + rng.uniform(0, ve[i] - lo)
            break
    return out


def resample(a: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """A layer's members drawn to the common ensemble size."""
    a = np.asarray(a, dtype="float64")
    if len(a) == m:
        return rng.permutation(a)
    return rng.choice(a, size=m, replace=True)


# -- the job --------------------------------------------------------------------


class SoonJob:
    """Runs beside the 10-minute nowcast job and reuses its sources, settings
    and last result."""

    def __init__(self, nowcast_job, publisher=None, clock=utcnow):
        self.nj = nowcast_job
        self.s: Settings = nowcast_job.s
        self.db = nowcast_job.db
        self.p: ImminentParams = self.s.nowcast.imminent
        self.publisher = publisher
        self.clock = clock
        self.house = (self.s.site.latitude, self.s.site.longitude)
        self.frame: tuple[datetime, np.ndarray] | None = None
        self.alert_on = False
        self.on_since: datetime | None = None
        self.last: Soon | None = None
        self._record: tuple[datetime, dict] | None = None
        self.mf_frame: tuple[datetime, np.ndarray] | None = None
        self.mf_motion: tuple[datetime, tuple[float, float]] | None = None

    def _track_record(self, now: datetime) -> dict | None:
        """verify() at most once an hour: it reads 30 days of checks and gauge."""
        if self._record is None or now - self._record[0] >= timedelta(hours=1):
            try:
                self._record = (now, verify(self.s, self.db, now))
            except Exception as e:
                log.warning("rain-soon record failed: %s", e)
                self._record = (now, self._record[1] if self._record else None)
        return self._record[1]

    # newest radar frame, at most one read per new frame
    def _radar_frame(self, now: datetime) -> tuple[datetime, np.ndarray] | None:
        src = self.nj.source
        refs = src.list_frames(now - timedelta(minutes=12), now)
        if refs:
            ref = refs[-1]
            if self.frame is None or ref.scan_start > self.frame[0]:
                fr = src.read(ref, self.nj.grid)
                self.frame = (fr.time, fr.tb)
        return self.frame

    # Météo-France's Antilles radar at satellite sites (Nevis)
    def _mf_frame(self, now: datetime) -> tuple[datetime, np.ndarray] | None:
        arc = self.nj.mf_archive
        have = arc.available(now - timedelta(minutes=12), now)
        if not have:
            return None
        t = max(have)
        if self.mf_frame is None or t > self.mf_frame[0]:
            self.mf_frame = (t, arc._read(str(have[t])))
        return self.mf_frame

    def _mf_motion(self, t: datetime, rate: np.ndarray, now: datetime) -> tuple[tuple[float, float] | None, str]:
        """(east, south) px/min: the rain's shift over 20 min, re-tracked every
        30 min; the stations' or model steering when there is too little rain."""
        if self.mf_motion is not None and t - self.mf_motion[0] < timedelta(minutes=30):
            return self.mf_motion[1], "tracked radar motion"
        arc = self.nj.mf_archive
        t0 = t - timedelta(minutes=20)
        have = arc.available(t0, t0)
        if have and float(np.nanmean(rate >= 0.1)) >= self.s.nowcast.radar_min_motion_wet_fraction:
            dx, dy = rain_shift(arc._read(str(have[t0])), rate)
            self.mf_motion = (t, (dx / 20.0, dy / 20.0))
            return self.mf_motion[1], "tracked radar motion"
        return self._motion(now)

    def _motion(self, now: datetime) -> tuple[tuple[float, float] | None, str]:
        """(east, south) px/min near the house, and where it came from. The
        saved motion field is only used at radar sites: elsewhere it is how
        the satellite's high cloud tops move, which is not how the trade
        showers under them do."""
        g = self.nj.grid
        kx, ky = pixel_km(g, self.house[0])
        path = Path(self.s.goes.tiles_dir) / "motion_latest.npz"
        try:
            if self.nj.radar_frames and path.exists():
                with np.load(path) as z:
                    ft = datetime.fromisoformat(str(z["frame_time"]))
                    reliable = bool(z["reliable"]) if "reliable" in z else True
                    if reliable and (now - ft).total_seconds() <= 40 * 60 and z["velocity"].shape[1:] == g.shape:
                        V = z["velocity"]
                        step = float(z["step_minutes"])
                        mask = g.disk_mask(*self.house, 15.0)
                        u, v = float(np.nanmean(V[0][mask])), float(np.nanmean(V[1][mask]))
                        if np.isfinite(u) and np.isfinite(v):
                            return (u / step, v / step), "tracked radar motion"
        except Exception as e:
            log.debug("motion field unreadable: %s", e)
        st = self._steering(now)
        if st is None:
            return None, "none"
        (east, north), how = st
        return (east / 60 / kx, -north / 60 / ky), how

    def _steering(self, now: datetime) -> tuple[tuple[float, float], str] | None:
        """Steering (east, north km/h) for shallow showers: the last nowcast's
        when fresh, else station wind, model wind, or the usual trades."""
        last = self.nj.last
        st = (last.layers or {}).get("steering") if last is not None else None
        if st and (now - last.issued_at).total_seconds() <= 30 * 60:
            a = math.radians(st["from_deg"])
            return (-st["speed_kmh"] * math.sin(a), -st["speed_kmh"] * math.cos(a)), st["source"]
        nc = self.s.nowcast.nearcast
        try:
            w = ncmod.wind_vector(self.nj._station_wind(now), nc.wind_to_steering)
            if w:
                return w, "station wind"
        except Exception as e:
            log.debug("station wind unavailable: %s", e)
        try:
            vals, _ = self.nj._model_values(now)
            w = bgmod.model_wind(vals, now, nc.wind_to_steering) if vals is not None else None
            if w:
                return w, "model wind"
        except Exception as e:
            log.debug("model wind unavailable: %s", e)
        if self.nj.radar_frames:
            return None
        bg = self.s.nowcast.background
        a = math.radians(bg.default_from_deg)
        return (-bg.default_speed_kmh * math.sin(a), -bg.default_speed_kmh * math.cos(a)), "default trades"

    def _raining_now(self, now: datetime) -> tuple[bool | None, str | None]:
        """The house's own rain-rate sensor(s). None when there is none or it
        has not reported recently."""
        station_keys = {k for st in self.s.stations for k in (st.rain_key,) if k}
        keys = [e for e in self.s.home_assistant.entities
                if e.kind == "rate" and e.quantity == "rain_rate" and e.key not in station_keys]
        if not keys:
            return None, None
        src, _, unit = self.nj._units()
        seen = None
        for e in keys:
            df = self.db.load_observations(src, e.key, now - timedelta(hours=6), now + timedelta(minutes=1))
            df = df[df["value"].notna()] if not df.empty else df
            if df.empty:
                continue
            v = units.to_canonical("rain_rate", unit.get(e.key), float(df["value"].iloc[-1]))
            age = (now - df["ts"].iloc[-1].to_pydatetime()).total_seconds() / 60
            # A rate sensor reports on change, so a dry reading holds until
            # the next one. A wet one is trusted only while recent: during
            # rain the rate keeps changing, so an old wet value means the
            # sensor (or the link to it) has gone quiet.
            seen = bool(seen) or (v >= self.p.rain_rate_mm_h and age <= self.p.rain_now_max_age_minutes)
        return seen, keys[0].key

    def assess(self, now: datetime | None = None) -> Soon:
        now = now or self.clock()
        p = self.p
        rng = np.random.default_rng(int(now.timestamp()) // 60)
        layers: dict = {}
        arrivals: list[np.ndarray] = []
        primary = False
        mf_radar: np.ndarray | None = None
        pending_sat: dict | None = None
        station_wet = False

        try:
            raining, rkey = self._raining_now(now)
        except Exception as e:
            log.warning("house rain sensor unavailable: %s", e)
            raining, rkey = None, None
        if raining is not None:
            layers["house"] = {"raining": raining, "sensor": rkey}

        if self.nj.radar_frames:
            try:
                fr = self._radar_frame(now)
                if fr is None:
                    layers["radar"] = {"status": "unavailable", "detail": "no radar frame in the last 12 min"}
                else:
                    age = (now - fr[0]).total_seconds() / 60
                    if age > p.max_radar_age_minutes:
                        layers["radar"] = {"status": "stale", "age_min": round(age, 1)}
                    else:
                        mv, how = self._motion(now)
                        a = radar_arrivals(fr[1], self.nj.grid, fr[0], now, self.house, mv or (0.0, 0.0), p, rng)
                        pr, mins = summarise(a, p.window_minutes, p.horizon_minutes)
                        layers["radar"] = {"status": "ok", "age_min": round(age, 1), "motion": how,
                                           "prob": round(pr, 3), "minutes": None if mins is None else round(mins)}
                        arrivals.append(a)
                        primary = True
            except Exception as e:
                log.warning("radar layer failed: %s", e)
                layers["radar"] = {"status": "unavailable", "detail": str(e)}
        else:
            last = self.nj.last
            if last is None or not last.current or (now - last.issued_at).total_seconds() > p.max_nowcast_age_minutes * 60:
                layers["satellite"] = {"status": "stale" if last is not None else "unavailable"}
            elif "house" in last.points:
                thr = p.rain_rate_mm_h * last.step_minutes / 60
                a = resample(member_arrivals(last.valid_end, last.points["house"], last.step_minutes, now, thr, rng),
                             p.members, rng)
                sat_pts = getattr(last, "sat_points", None) or {}
                a_sat = None
                if "house" in sat_pts:
                    a_sat = resample(member_arrivals(last.valid_end, sat_pts["house"], last.step_minutes, now, thr,
                                                     rng), p.members, rng)
                pending_sat = {"full": a, "sat": a_sat,
                               "frame_age_min": round((now - last.frame_time).total_seconds() / 60)}
                primary = True

        if not self.nj.radar_frames and p.mf_radar_layer and getattr(self.nj, "mf_archive", None) is not None:
            try:
                fr = self._mf_frame(now)
                if fr is None:
                    layers["radar"] = {"status": "unavailable", "detail": "no Météo-France frame in the last 12 min"}
                else:
                    age = (now - fr[0]).total_seconds() / 60
                    if age > p.max_radar_age_minutes:
                        layers["radar"] = {"status": "stale", "age_min": round(age, 1)}
                    else:
                        mv, how = self._mf_motion(fr[0], fr[1], now)
                        a = radar_arrivals(fr[1], self.nj.grid, fr[0], now, self.house, mv or (0.0, 0.0), p, rng)
                        pr, mins = summarise(a, p.window_minutes, p.horizon_minutes)
                        layers["radar"] = {"status": "ok", "age_min": round(age, 1), "motion": how,
                                           "prob": round(pr, 3), "minutes": None if mins is None else round(mins)}
                        arrivals.append(a)
                        mf_radar, primary = a, True
            except Exception as e:
                log.warning("Météo-France radar layer failed: %s", e)
                layers["radar"] = {"status": "unavailable", "detail": str(e)}

        nc = self.s.nowcast.nearcast
        if nc.enabled and any(st.rain_key for st in self.s.stations):
            try:
                steer = self._steering(now)
                raining_st = self.nj._station_rain(now)
                ve = [now + timedelta(minutes=k + 1) for k in range(p.horizon_minutes)]
                if steer is not None:
                    out, diag = ncmod.showers({"house": self.house}, raining_st, steer[0], ve, 1, now, nc, p.members, rng)
                    m = out["house"]
                    wet = m > 0
                    a = np.where(wet.any(axis=1), wet.argmax(axis=1) + rng.uniform(0, 1, len(m)), np.inf)
                    pr, _ = summarise(a, p.window_minutes, p.horizon_minutes)
                    station_wet = bool(raining_st) or pr > 0
                    layers["stations"] = {"status": "ok", "prob": round(pr, 3), "steering": steer[1],
                                          "raining": [r.name for r in raining_st],
                                          "arrivals": [{"station": d["station"], "minutes": d["minutes_from_now"],
                                                        "chance": d["chance"]} for d in diag]}
                    arrivals.append(a)
            except Exception as e:
                log.warning("station layer failed: %s", e)
                layers["stations"] = {"status": "unavailable", "detail": str(e)}

        if pending_sat is not None:
            a_full, a_sat = pending_sat["full"], pending_sat["sat"]
            p_full, _ = summarise(a_full, p.window_minutes, p.horizon_minutes)
            p_sat = summarise(a_sat, p.window_minutes, p.horizon_minutes)[0] if a_sat is not None else None
            # The model background counts only with evidence of a shower now.
            evidence = station_wet or bool(raining) or (p_sat is not None and p_sat >= p.evidence_probability)
            use_full = not p.model_needs_evidence or a_sat is None or evidence
            a = a_full if use_full else a_sat
            pr, _ = summarise(a, p.window_minutes, p.horizon_minutes)
            layers["satellite"] = {"status": "ok", "prob": round(pr, 3), "frame_age_min": pending_sat["frame_age_min"],
                                   "with_model": round(p_full, 3),
                                   "cloud_tops_only": None if p_sat is None else round(p_sat, 3),
                                   "model_counted": use_full}
            arrivals.append(a)

        alert_at = p.alert_probability
        if p.radar_decides and mf_radar is not None:
            arrivals, alert_at = [mf_radar], p.radar_alert_probability
            layers["radar"]["decides"] = True
            for k in ("satellite", "stations"):
                if k in layers:
                    layers[k]["counted"] = False

        if raining:
            arrivals.append(np.zeros(p.members))

        if not arrivals:
            return Soon(now, "unavailable", window_minutes=p.window_minutes, layers=layers,
                        detail="no current radar, satellite, station or house reading")
        a = np.min(np.vstack(arrivals), axis=0)
        prob, mins = summarise(a, p.window_minutes, p.horizon_minutes)
        return Soon(now, "ok" if primary or raining is not None else "partial", prob=prob, minutes_until=mins,
                    raining_now=bool(raining), window_minutes=p.window_minutes, layers=layers, alert_at=alert_at)

    def _update_alert(self, r: Soon) -> None:
        p = self.p
        at = p.alert_probability if r.alert_at is None else r.alert_at
        if not r.available:
            self.alert_on, self.on_since = False, None
            return
        if not self.alert_on and (r.raining_now or r.prob >= at):
            self.alert_on, self.on_since = True, r.issued_at
        elif self.alert_on and not r.raining_now and r.prob < at - p.alert_hysteresis:
            if self.on_since is None or (r.issued_at - self.on_since).total_seconds() >= p.min_on_minutes * 60:
                self.alert_on, self.on_since = False, None
        r.alert = self.alert_on
        r.reason = ("raining now" if r.raining_now else "forecast") if r.alert else ""

    def run_once(self) -> dict:
        now = self.clock()
        try:
            r = self.assess(now)
        except Exception as e:  # never stop the service
            log.exception("rain-soon check failed")
            r = Soon(now, "unavailable", window_minutes=self.p.window_minutes, detail=str(e))
        self._update_alert(r)
        r.record = self._track_record(now)
        self.last = r
        if hasattr(self.db, "insert_soon"):
            try:
                self.db.insert_soon({"issued_at": r.issued_at, "status": r.status, "prob": r.prob,
                                     "minutes_until": r.minutes_until, "raining_now": r.raining_now,
                                     "alert": r.alert, "layers": r.layers or None})
            except Exception as e:
                log.warning("rain-soon check not stored: %s", e)
        if self.publisher is not None:
            try:
                self.publisher.publish_soon(r)
            except Exception as e:
                log.error("MQTT publish (rain soon) failed: %s", e)
        return {"status": r.status, "prob": r.prob, "minutes_until": r.minutes_until, "alert": r.alert}


# -- how well it has done -------------------------------------------------------


def rain_onsets(settings: Settings, db, start: datetime, end: datetime, dry_gap_minutes: float = 30) -> tuple[list, str]:
    """Times rain started at the scored gauge: a wet reading after at least
    `dry_gap_minutes` with none."""
    key = settings.pairing.get("precipitation")
    spec = {e.key: e for e in settings.home_assistant.entities}.get(key)
    if spec is None:
        return [], key or "none"
    src = settings.home_assistant.source_name
    df = db.load_observations(src, key, start, end)
    if df.empty:
        return [], key
    s = df.set_index("ts")["value"]
    if spec.kind == "rate":
        meta = db.series_meta(src)
        unit = dict(zip(meta["key"], meta["unit"])).get(key) if meta is not None and not meta.empty else None
        f = units.to_canonical("rain_rate", unit, 1.0)
        wet_t = s.index[(s * f) >= settings.nowcast.imminent.rain_rate_mm_h]
    else:
        inc = increments(s, settings.home_assistant.reset_noise_tolerance.get(key, 0.0))
        wet_t = inc.index[inc > 0]
    out, prev = [], None
    for t in wet_t:
        if prev is None or (t - prev).total_seconds() > dry_gap_minutes * 60:
            out.append(t)
        prev = t
    return [t for t in out if t >= pd.Timestamp(start)], key


def _gauge_observed(settings: Settings, db, key: str, start: datetime, now: datetime):
    """A test (t0, t1) → was the gauge reading throughout? From its first
    stored reading, leaving out hours the rollup marked incomplete."""
    df = db.load_observations(settings.home_assistant.source_name, key, start, now)
    df = df[df["value"].notna()]
    first = pd.to_datetime(df["ts"], utc=True).min() if not df.empty else None
    h = db.load_obs_hourly(key, start, now)
    bad = set(pd.to_datetime(h.loc[~h["complete"].astype(bool), "hour_end"], utc=True)) if not h.empty else set()

    def observed(t0, t1) -> bool:
        if first is None or t0 < first or t1 > pd.Timestamp(now):
            return False
        return not {pd.Timestamp(t0).ceil("h"), pd.Timestamp(t1).ceil("h")} & bad

    return observed


def verify(settings: Settings, db, now: datetime, days: int = 30) -> dict:
    """How the alerts have done: alerts followed by rain, and rain starts
    that were warned of (with how many minutes' notice)."""
    start = now - timedelta(days=days)
    rows = db.load_soon(start, now) if hasattr(db, "load_soon") else pd.DataFrame()
    out = {"days": days, "checks": int(len(rows))}
    if rows.empty:
        return out
    onsets, key = rain_onsets(settings, db, start, now)
    out["gauge"] = key
    rows = rows.sort_values("issued_at")
    al = rows["alert"].fillna(False).astype(bool).to_numpy()
    prev = np.concatenate([[False], al[:-1]])
    starts = rows[al & ~prev]
    forecast_alerts = starts[~starts["raining_now"].fillna(False).astype(bool)]
    win = timedelta(minutes=settings.nowcast.imminent.window_minutes + 10)
    # An alert can only be judged where the gauge was reading, and once its
    # window is over: before the gauge was added it was not a false alarm.
    judged = _gauge_observed(settings, db, key, start, now)
    warned_at = pd.to_datetime(forecast_alerts["issued_at"], utc=True)
    forecast_alerts = forecast_alerts.loc[np.array([judged(t, t + win) for t in warned_at], dtype=bool)]
    on = pd.DatetimeIndex(onsets) if onsets else pd.DatetimeIndex([], tz="UTC")
    # Only score rain starts while the check was running (a usable check in
    # the 10 minutes before), not ones from before it existed or during gaps.
    ok_t = pd.DatetimeIndex(pd.to_datetime(rows.loc[rows["status"] != "unavailable", "issued_at"], utc=True))
    if len(on):
        on = pd.DatetimeIndex([o for o in on if ((ok_t <= o) & (ok_t >= o - timedelta(minutes=10))).any()],
                              tz="UTC")
    hits = 0
    for t in pd.to_datetime(forecast_alerts["issued_at"], utc=True):
        if len(on) and ((on >= t) & (on <= t + win)).any():
            hits += 1
    out["alerts"] = int(len(forecast_alerts))
    out["alerts_followed_by_rain"] = hits
    leads, warned = [], 0
    for o in on:
        before = warned_at[(warned_at <= o) & (warned_at >= o - timedelta(minutes=30))]
        if len(before):
            warned += 1
            leads.append((o - before.max()).total_seconds() / 60)
    out["rain_starts"] = int(len(on))
    out["rain_starts_warned"] = warned
    out["median_lead_min"] = round(float(np.median(leads)), 1) if leads else None
    return out
