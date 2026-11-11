"""A synthetic, in-memory stand-in for the database so the page can be
developed and tested without TimescaleDB. `nevis web --demo` uses it and the
page shows a DEMO banner; nothing here is ever presented as real data."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from nevis_forecast.timeutil import utcnow


class DemoDatabase:
    def __init__(self, models: list[str], days: int = 30, seed: int = 7):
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
                noise = rng.normal(0, 0.05 + 0.004 * lead) * (base > 0.02)
                val = np.clip(base + noise, 0, None).round(2)
                runs.append({"run_id": run_id, "model": m, "fetched_at": it, "model_init_time": it.floor("6h"),
                             "grid_elevation": 763.0})
                rows.append(pd.DataFrame({"run_id": run_id, "variable": "precipitation", "valid_time": vt, "value": val}))
        self.runs = pd.DataFrame(runs)
        self.values = pd.concat(rows, ignore_index=True)
        self.values = self.values.merge(self.runs[["run_id", "model", "fetched_at"]], on="run_id")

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

    def load_obs_hourly(self, key, start, end):
        o = self.obs
        return o[(o["hour_end"] > pd.Timestamp(start)) & (o["hour_end"] <= pd.Timestamp(end))].copy()

    def coverage_intervals(self, source, start, end):
        return [(s, e) for s, e in self.coverage if e > start and s < end]

    def last_covered_end(self, source):
        return max(e for _, e in self.coverage)

    def latest_catchment(self):
        return None
