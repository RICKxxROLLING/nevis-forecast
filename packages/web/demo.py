"""A synthetic, in-memory stand-in for the database so the page can be
developed and tested without TimescaleDB. `nevis web --demo` uses it and the
page shows a DEMO banner; nothing here is ever presented as real data."""

from __future__ import annotations

import pathlib
from datetime import timedelta

import numpy as np
import pandas as pd

from nevis_forecast.timeutil import utcnow


class DemoTiles:
    """Synthetic satellite frames: cold shower cells drifting west on the
    trades over a warm sea. For developing the loop only."""

    def __init__(self, now: pd.Timestamp, shape=(86, 226), step_min=10, seed=3):
        rng = np.random.default_rng(seed)
        self.shape, self.step = shape, step_min
        self.t_end = now.floor("10min") + pd.Timedelta(minutes=3)
        h, w = shape
        self.cells = [(rng.uniform(5, h - 5), rng.uniform(40, w + 60), rng.uniform(3, 9), rng.uniform(215, 250))
                      for _ in range(9)]
        self.u_px = -2.2   # px per step, westward (≈ 28 km/h)
        self.v_px = 0.2
        yy, xx = np.mgrid[0:h, 0:w]
        self.yy, self.xx = yy, xx
        self.base = 296 + rng.normal(0, 0.6, shape)

    def _frame(self, k: int) -> np.ndarray:
        tb = self.base.copy()
        for (r, c, s, tmin) in self.cells:
            rr, cc = r + self.v_px * k, c + self.u_px * k
            g = np.exp(-((self.yy - rr) ** 2 + (self.xx - cc) ** 2) / (2 * s * s))
            tb = np.minimum(tb, 296 - (296 - tmin) * g)
        return tb.astype("float32")

    def recent(self, since, until=None):
        out = []
        for k in range(-36, 1):
            t = self.t_end + pd.Timedelta(minutes=self.step * k)
            if pd.Timestamp(since) <= t <= pd.Timestamp(until or t):
                out.append((t.to_pydatetime(), self._frame(k)))
        return out

    def radar(self):
        lat = np.round(17.23 - np.arange(16) * 0.01, 3)
        lon = np.round(-62.67 + np.arange(16) * 0.01, 3)
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        issued = self.t_end + pd.Timedelta(minutes=1)
        steps, probs, rates = [], [], []
        for k in range(21):
            cx = -62.48 - 0.0075 * k                               # moving west ~27 km/h
            d = np.hypot((lo - cx) * 106, (la - 17.16 - 0.0005 * k) * 111)
            p = np.clip(0.85 * np.exp(-(d / 2.5) ** 2) + 0.06, 0, 1)
            probs.append(p)
            rates.append(np.round(8 * np.exp(-(d / 2.0) ** 2), 1))
            steps.append((issued + pd.Timedelta(minutes=10 * (k + 1))).to_pydatetime())
        return {"prob": np.array(probs, dtype="float32"), "rate": np.array(rates, dtype="float32"), "valid_end": steps,
                "issued_at": issued.to_pydatetime(), "status": "ok", "grid": [17.08, 17.23, -62.67, -62.52, 0.01],
                "step_minutes": 10, "layered": True}

    def motion(self):
        V = np.empty((2,) + self.shape, dtype="float32")
        V[0], V[1] = self.u_px, self.v_px
        return {"velocity": V, "frame_time": self.t_end.to_pydatetime(), "step_minutes": self.step}


class DemoVisTiles:
    """Synthetic visible frames: a field of small trade cumulus drifting west
    over a dark sea, on the visible strip's 0.01° grid."""

    def __init__(self, now: pd.Timestamp, shape=(61, 201), seed=5):
        rng = np.random.default_rng(seed)
        self.shape = shape
        self.t_end = now.floor("10min") + pd.Timedelta(minutes=4)
        h, w = shape
        self.cells = [(rng.uniform(0, h), rng.uniform(0, w + 120), rng.uniform(1.0, 3.5)) for _ in range(120)]
        self.yy, self.xx = np.mgrid[0:h, 0:w]

    def _frame(self, k: int) -> np.ndarray:
        r = np.full(self.shape, 0.03, dtype="float32")
        for (y, x, s) in self.cells:
            g = np.exp(-((self.yy - y - 0.1 * k) ** 2 + (self.xx - x + 4.5 * k) ** 2) / (2 * s * s))
            r = np.maximum(r, 0.03 + 0.5 * g)
        return r.astype("float32")

    def recent(self, since, until=None):
        out = []
        for k in range(-12, 1):
            t = self.t_end + pd.Timedelta(minutes=10 * k)
            if pd.Timestamp(since) <= t <= pd.Timestamp(until or t):
                out.append((t.to_pydatetime(), self._frame(k)))
        return out


class DemoDatabase:
    def __init__(self, models: list[str], days: int = 30, seed: int = 7):
        self.models = list(models)
        rng = np.random.default_rng(seed)
        now = pd.Timestamp(utcnow()).floor("h")
        self.now = now
        hrs = pd.date_range(now - pd.Timedelta(days=days), now + pd.Timedelta(days=5), freq="h", tz="UTC")
        local_hour = hrs.tz_convert("America/St_Kitts").hour
        # Trade-wind showers: frequent, short, a little more by night.
        p = 0.07 + 0.04 * np.cos((local_hour - 3) / 24 * 2 * np.pi)
        truth = np.where(rng.random(len(hrs)) < p, rng.exponential(1.2, len(hrs)), 0.0)
        self.truth = pd.Series(truth, index=hrs)

        obs = self.truth[self.truth.index <= now]
        complete = np.ones(len(obs), dtype=bool)
        complete[-60:-54] = False  # a short VPN outage
        self.obs = pd.DataFrame({"hour_end": obs.index, "value": obs.to_numpy(), "complete": complete})
        gap_start = obs.index[-60] - pd.Timedelta(hours=1)
        self.coverage = [(obs.index[0].to_pydatetime() - timedelta(hours=1), gap_start.to_pydatetime()),
                         (obs.index[-54].to_pydatetime(), utcnow() - timedelta(seconds=30))]

        # Models smear the truth in time and under-forecast (they think it's ocean),
        # each with its own bias; error grows with lead time.
        smooth = self.truth.rolling(5, center=True, min_periods=1).mean()
        rows, runs = [], []
        run_id = 0
        issue_times = pd.date_range(now - pd.Timedelta(days=days), now, freq="h", tz="UTC") + pd.Timedelta(minutes=7)
        issue_times = issue_times[issue_times <= pd.Timestamp(utcnow())]
        for mi, m in enumerate(models):
            bias = [0.55, 0.7, 0.45, 0.6, 0.5][mi % 5]
            for it in issue_times:
                run_id += 1
                vt = pd.date_range(it.floor("h") + pd.Timedelta(hours=1), periods=96, freq="h", tz="UTC")
                lead = np.arange(1, 97)
                base = smooth.reindex(vt).fillna(0).to_numpy() * bias
                # Real models change only when a new cycle runs (every 6 h
                # here); fetches in between repeat it. Each cycle carries a
                # bias that shrinks with lead, so successive runs converge.
                cycle = it.floor("6h")
                crng = np.random.default_rng(abs(hash((m, cycle.value))) % 2**32)
                drift = 1 + crng.normal(0, 0.006 * lead)
                base = base * np.clip(drift, 0.2, None)
                noise = crng.normal(0, 0.05 + 0.004 * lead) * (base > 0.02)
                val = np.clip(base + noise, 0, None).round(2)
                runs.append({"run_id": run_id, "model": m, "fetched_at": it, "model_init_time": it.floor("6h"),
                             "grid_elevation": 763.0})
                rows.append(pd.DataFrame({"run_id": run_id, "variable": "precipitation", "valid_time": vt, "value": val}))
        if "arome_antilles" in models:
            # Nevis's own 1 km trial: one 00 UTC run a night, ready ~11:45 UTC,
            # sharper in time than the global models and less dry.
            sharp = self.truth.rolling(2, center=True, min_periods=1).mean()
            for day in pd.date_range((now - pd.Timedelta(days=days)).floor("D"), now.floor("D"), freq="D", tz="UTC"):
                it = day + pd.Timedelta(hours=11, minutes=45)
                if it > pd.Timestamp(utcnow()):
                    continue
                run_id += 1
                vt = pd.date_range(day + pd.Timedelta(hours=1), periods=54, freq="h", tz="UTC")
                crng = np.random.default_rng(int(day.value // 10**9) % 2**32)
                val = np.clip(sharp.reindex(vt).fillna(0).to_numpy() * 0.85 * np.clip(1 + crng.normal(0, 0.3, 54), 0, None), 0, None)
                runs.append({"run_id": run_id, "model": "wrf_1km", "fetched_at": it, "model_init_time": day,
                             "grid_elevation": 563.0})
                rows.append(pd.DataFrame({"run_id": run_id, "variable": "precipitation", "valid_time": vt,
                                          "value": val.round(2)}))
        self.runs = pd.DataFrame(runs)
        self.values = pd.concat(rows, ignore_index=True)
        self.values = self.values.merge(self.runs[["run_id", "model", "fetched_at"]], on="run_id")
        self._attach_nowcast()

    # -- the Database methods the web layer uses ------------------------------------

    def ping(self) -> bool:
        return True

    def latest_runs(self, models):
        r = self.runs[self.runs["model"].isin(models)].sort_values("fetched_at").groupby("model").tail(1)
        return [dict(x) for x in r.to_dict("records")]

    def run_values(self, run_ids, variables):
        v = self.values[self.values["run_id"].isin(run_ids) & self.values["variable"].isin(variables)]
        return v[["run_id", "variable", "valid_time", "value"]].copy()

    def dayahead_forecasts(self, variable, start, end, min_lead_h):
        v = self.values[(self.values["variable"] == variable)
                        & (self.values["valid_time"] > pd.Timestamp(start))
                        & (self.values["valid_time"] <= pd.Timestamp(end))
                        & (self.values["valid_time"] - self.values["fetched_at"] >= pd.Timedelta(hours=min_lead_h))]
        v = v.sort_values("fetched_at").groupby(["model", "valid_time"]).tail(1)
        return v[["model", "valid_time", "value", "fetched_at"]].copy()

    def load_forecast_values(self, model, variable, start, end):
        v = self.values[(self.values["model"] == model) & (self.values["variable"] == variable)
                        & (self.values["fetched_at"] >= pd.Timestamp(start) - pd.Timedelta(days=4))
                        & (self.values["fetched_at"] < pd.Timestamp(end))]
        return v[["fetched_at", "valid_time", "value"]].copy()

    def run_window_totals(self, models, variable, start, end, issued_since):
        v = self.values[(self.values["variable"] == variable) & self.values["model"].isin(models)
                        & (self.values["fetched_at"] >= pd.Timestamp(issued_since))
                        & (self.values["fetched_at"] <= pd.Timestamp(end))
                        & (self.values["valid_time"] > pd.Timestamp(start))
                        & (self.values["valid_time"] <= pd.Timestamp(end))]
        if v.empty:
            return pd.DataFrame(columns=["model", "fetched_at", "model_init_time", "total", "hours"])
        g = v.groupby(["run_id", "model", "fetched_at"], as_index=False).agg(total=("value", "sum"), hours=("value", "count"))
        g["model_init_time"] = g["fetched_at"].dt.floor("6h")
        return g[["model", "fetched_at", "model_init_time", "total", "hours"]].sort_values(["model", "fetched_at"])

    def load_forecast_values_near(self, model, variable, start, end, hour_utc, lookback_h=7):
        v = self.values[(self.values["model"] == model) & (self.values["variable"] == variable)
                        & (self.values["fetched_at"] >= pd.Timestamp(start)) & (self.values["fetched_at"] < pd.Timestamp(end))]
        h = v["fetched_at"].dt.hour
        v = v[((hour_utc - h + 24) % 24) < lookback_h]
        v = v[v["valid_time"] <= v["fetched_at"] + pd.Timedelta(hours=lookback_h + 25)]
        return v[["fetched_at", "valid_time", "value"]].copy()

    def load_obs_hourly(self, key, start, end):
        o = self.obs
        if key.startswith("pws2"):
            # The leeward station: rain shadow — less rain, some showers missed.
            rng = np.random.default_rng(5)
            o = o.copy()
            o["value"] = o["value"] * 0.55 * (rng.random(len(o)) > 0.3)
        return o[(o["hour_end"] > pd.Timestamp(start)) & (o["hour_end"] <= pd.Timestamp(end))].copy()

    def coverage_intervals(self, source, start, end):
        return [(s, e) for s, e in self.coverage if e > start and s < end]

    def last_covered_end(self, source):
        return max(e for _, e in self.coverage)

    def latest_catchment(self):
        return None

    def latest_mos_attempt(self):
        return {"version": "mos-v1-demo", "trained_at": self.now.to_pydatetime(), "n_cases": 9, "promoted": False,
                "reason": "pass-through: waiting for data",
                "metrics": {"gate": {"open": False, "items": [
                    {"name": "complete day-ahead cases", "have": 9, "need": 180},
                    {"name": "wet days (≥ 1 mm)", "have": 2, "need": 30}]}}}

    def active_mos_model(self):
        return None

    def latest_soon(self):
        from nevis_forecast.timeutil import utcnow

        return {"issued_at": utcnow() - pd.Timedelta(minutes=1), "status": "ok", "prob": 0.2,
                "minutes_until": None, "raining_now": False, "alert": False,
                "layers": {"satellite": {"status": "ok", "prob": 0.3, "frame_age_min": 18},
                           "stations": {"status": "ok", "prob": 0.25, "steering": "station wind",
                                        "raining": ["ISAINT9262"],
                                        "arrivals": [{"station": "ISAINT9262", "minutes": 7, "chance": 0.4}]}}}

    def latest_wrf_field(self):
        rows = self.wrf_fields(1)
        return rows[0] if rows else None

    def wrf_fields(self, n):
        """Synthetic 1 km model runs (Nevis only), newest first: trade-wind
        showers drifting west, heavier on the windward slopes of two island
        peaks. Each earlier nightly run sees the same showers with more error
        in place and timing, and misses some, as a lagged ensemble does."""
        if "arome_antilles" not in self.models:            # Beach: no WRF trial
            return []
        import os

        real = os.environ.get("NEVIS_DEMO_WRF")             # a real run's fields.npz, for previewing it
        if real:
            from datetime import datetime as _dt

            from nevis_forecast.wrf.post import field_row

            z = np.load(real)
            first = _dt.fromisoformat(str(z["valid_end"][0]))
            cycle = first - timedelta(hours=1)
            return [field_row(pathlib.Path(real), cycle, utcnow() - timedelta(minutes=30), "wrf_1km",
                              {"compute_seconds": None})]
        latest = (self.now - pd.Timedelta(hours=self.now.hour)).floor("D")
        return [self._wrf_run(latest, j) for j in range(n)]

    def _wrf_run(self, latest, j):
        import gzip

        from nevis_forecast.wrf.post import encode_rain

        rng = np.random.default_rng(11)
        lats = np.round(np.arange(17.42, 16.98 - 1e-9, -0.01), 6)
        lons = np.round(np.arange(-62.90, -62.38 + 1e-9, 0.01), 6)
        la, lo = np.meshgrid(lats, lons, indexing="ij")
        km = lambda a, b: np.hypot((la - a) * 111, (lo - b) * 106)
        terrain = (985 * np.exp(-(km(17.15, -62.58) / 2.6) ** 2)
                   + 1150 * np.exp(-(km(17.37, -62.80) / 2.8) ** 2)
                   + 450 * np.exp(-(np.hypot((la - 17.30 + (lo + 62.72) * 0.9) * 111 / 0.8, (lo + 62.72) * 106 / 5)) ** 2))
        land = terrain > 25
        # The same showers for every run, born at hours relative to the newest cycle.
        cells = [(rng.uniform(16.98, 17.42), rng.uniform(-62.40, -61.6), rng.uniform(1.5, 4), rng.uniform(2, 12),
                  rng.uniform(-48, 48)) for _ in range(140)]
        err = np.random.default_rng(100 + j)
        mine = [(clat + err.normal(0, 0.03 * j), clon, r, peak, born + err.normal(0, 1.2 * j))
                for clat, clon, r, peak, born in cells if err.random() > 0.15 * j]
        cycle = latest - pd.Timedelta(days=j)
        times = [cycle + pd.Timedelta(hours=h) for h in range(1, 55)]
        rain = np.zeros((len(times), len(lats), len(lons)), dtype="float32")
        for k, tt in enumerate(times):
            h = (tt - latest).total_seconds() / 3600
            for clat, clon, r, peak, born in mine:
                age = h - born
                if not 0 <= age <= 3:
                    continue
                x = clon - 0.20 * age                        # ~22 km/h toward the west
                rain[k] += peak * np.sin(np.pi * age / 3) * np.exp(-(km(clat, x) / r) ** 2)
            rain[k] *= 1 + terrain / 600                     # windward/orographic boost
        rain[rain < 0.1] = 0
        return {"cycle": cycle.to_pydatetime(), "issued_at": (cycle + pd.Timedelta(hours=5)).to_pydatetime(),
                "model": "wrf_1km", "bounds": {"lat_min": 16.98, "lat_max": 17.42, "lon_min": -62.90, "lon_max": -62.38},
                "step_deg": 0.01, "shape": [len(lats), len(lons)], "valid_end": [x.to_pydatetime() for x in times],
                "rain_u8": gzip.compress(encode_rain(rain).tobytes()),
                "terrain_gz": gzip.compress(terrain.astype("float32").tobytes()),
                "land_gz": gzip.compress(np.packbits(land).tobytes()), "detail": {"compute_seconds": 3 * 3600}}

    def load_soon(self, start, end):
        return pd.DataFrame(columns=["issued_at", "status", "prob", "minutes_until", "raining_now", "alert"])

    def latest_calibrations(self):
        gate = {"open": False, "scored_key": "pws_rain_today", "items": [
            {"name": "models scored at the house's own gauge (still a nearby station; switch planned once the house gauge has a few weeks of data)", "have": 0, "need": 1},
            {"name": "complete hourly cases", "have": 212, "need": 500},
            {"name": "rainy hours", "have": 9, "need": 40}]}
        return [{"window_h": h, "adopted": False, "n": 212, "n_wet": 9, "params": None, "brier_raw": None,
                 "brier_calibrated": None, "fitted_at": self.now.to_pydatetime(),
                 "detail": {"reason": "waiting for verification data", "gate": gate}} for h in (1, 2, 3)]

    # -- climate stand-ins: a synthetic 1991– daily record with a dry 2026 ----------

    def load_climate_daily(self, source):
        if getattr(self, "_clim", None) is None:
            rng = np.random.default_rng(19)
            days = pd.date_range("1991-01-01", self.now.tz_convert(None).normalize() - pd.Timedelta(days=7), freq="D")
            doy = days.day_of_year.to_numpy()
            wet_p = 0.28 + 0.17 * np.sin((doy - 150) / 365 * 2 * np.pi)          # wetter Aug–Nov
            year_f = np.where(days.year == 2026, 0.6, 1.0) * rng.lognormal(0, 0.18, len(days.year.unique()))[days.year - 1991]
            rain = np.where(rng.random(len(days)) < wet_p, rng.gamma(0.7, 7.0, len(days)), 0.0) * year_f
            self._clim = pd.Series(rain.round(1), index=days.date)
        return self._clim.copy()

    def load_climate_index(self, name):
        seasons = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
        rng = np.random.default_rng(23)
        rows, v = [], 0.0
        for y in range(1991, 2027):
            for k, s in enumerate(seasons):
                if y == 2026 and k > 8:
                    break
                v = 0.85 * v + rng.normal(0, 0.35)
                rows.append((s, y, round(2.46 if (y, s) == (2026, "ASO") else v, 2)))
        return pd.DataFrame(rows, columns=["season", "year", "anom"])

    # -- Phase 1 nowcast stand-ins --------------------------------------------------

    def _attach_nowcast(self, seed: int = 11) -> None:
        rng = np.random.default_rng(seed)
        now = pd.Timestamp(utcnow())
        self.tiles = DemoTiles(now)
        self.vis_tiles = DemoVisTiles(now)
        runs, pts = [], []
        issues = pd.date_range(now.floor("10min") - pd.Timedelta(hours=24), now.floor("10min"), freq="10min", tz="UTC")
        issues = issues + pd.Timedelta(minutes=2)
        issues = issues[issues <= now]
        for i, it in enumerate(issues):
            status = "stale" if 40 <= i < 46 else "ok"   # a one-hour S3 outage
            frame = it - pd.Timedelta(minutes=12)
            runs.append({"run_id": i + 1, "issued_at": it.to_pydatetime(), "frame_time": frame.to_pydatetime(),
                         "status": status, "method": "steps" if status == "ok" else None, "n_frames": 3,
                         "step_minutes": 10, "wet_fraction": 0.03 if status == "ok" else None,
                         "motion": {"speed_kmh": 28.0, "from_deg": 78, "east_kmh": -27.4, "north_kmh": -5.8},
                         "detail": "newest frame is 70 min old (limit 35)" if status != "ok" else None,
                         "proxy_version": "ae1998-v1", "engine_version": "demo", "layers": None})
            if status != "ok":
                continue
            ve = [(frame + pd.Timedelta(minutes=10 * (k + 1))).to_pydatetime() for k in range(21)]
            wet = 0.5 + 0.5 * np.sin(i / 9)
            for name in ("house",):
                sat = np.where(rng.random((20, 21)) < 0.08 * wet, rng.exponential(0.6, (20, 21)), 0.0)
                warm = np.where(rng.random((20, 21)) < 0.03, rng.exponential(0.8, (20, 21)), 0.0)
                m = np.maximum(sat, warm).round(3)
                pts.append({"run_id": i + 1, "point": name, "valid_end": ve, "member_mm": m.tolist(),
                            "sat_member_mm": sat.round(3).tolist()})
            hours = sorted({(pd.Timestamp(v) - pd.Timedelta(minutes=5)).ceil("h") for v in ve})
            runs[-1]["layers"] = {
                "version": "bg-v1+near-v1",
                "low_cloud": {"source": "visible", "time": frame.isoformat(), "cover": 0.18},
                "steering": {"source": "station wind", "speed_kmh": 31.0, "from_deg": 82},
                "background": {"status": "ok", "n_models": 6, "points": {"house": [
                    {"hour_end": h.isoformat(), "models": 0.12, "multiplier": 0.7, "chance": 0.08,
                     "shower_mm": 0.6, "n_models": 6} for h in hours[:4]]}},
                "nearcast": {"status": "ok", "raining": [{"station": "ISAINT9262", "rain_mm": 0.5,
                                                          "last": (it - pd.Timedelta(minutes=3)).isoformat()}],
                             "arrivals": [{"station": "ISAINT9262", "point": "house", "rain_mm": 0.5,
                                           "rate_mm_h": 6.0, "eta": (it + pd.Timedelta(minutes=4)).isoformat(),
                                           "minutes_from_now": 4, "distance_km": 2.9, "off_track_km": 0.8,
                                           "chance": 0.51}]},
            } if i == len(issues) - 1 else None
        self.nc_runs = runs
        self.nc_points = pts


    def latest_nowcast(self):
        return dict(self.nc_runs[-1]) if self.nc_runs else None


    def nowcast_points(self, point, start, end, statuses=("ok", "dry")):
        by_id = {r["run_id"]: r for r in self.nc_runs}
        rows = []
        for p in self.nc_points:
            if p.get("point", point) != point:
                continue
            r = by_id[p["run_id"]]
            if r["status"] in statuses and pd.Timestamp(start) <= pd.Timestamp(r["issued_at"]) <= pd.Timestamp(end):
                rows.append({"run_id": r["run_id"], "issued_at": r["issued_at"], "frame_time": r["frame_time"],
                             "status": r["status"], "method": r["method"], "step_minutes": r["step_minutes"],
                             "valid_end": p["valid_end"], "member_mm": p["member_mm"],
                             "sat_member_mm": p.get("sat_member_mm")})
        df = pd.DataFrame(rows, columns=["run_id", "issued_at", "frame_time", "status", "method", "step_minutes",
                                         "valid_end", "member_mm", "sat_member_mm"])
        if not df.empty:
            df["issued_at"] = pd.to_datetime(df["issued_at"], utc=True)
        return df


    def nowcast_history(self, start, end):
        rows = [r for r in self.nc_runs if pd.Timestamp(start) <= pd.Timestamp(r["issued_at"]) <= pd.Timestamp(end)]
        return pd.DataFrame([{k: r[k] for k in ("issued_at", "frame_time", "status", "method")} for r in rows],
                            columns=["issued_at", "frame_time", "status", "method"])


    def goes_frame_stats(self, since, band=13):
        if band != 13:
            return {"frames": 66, "mean_bytes": 2.8e6, "max_bytes": 3.1e6, "newest": self.nc_runs[-1]["frame_time"]}
        return {"frames": 144, "mean_bytes": 1.6e6, "max_bytes": 1.85e6, "newest": self.nc_runs[-1]["frame_time"]}
