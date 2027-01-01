"""The MOS model, its evaluation, and the train → check → promote job.

Amount: quantile mapping of the model consensus (the multi-model median) onto
the observed distribution. It corrects the systematic bias, e.g. "the models
see sea, the gauge gets 40% more", without inventing timing skill.

Probability of ≥ 0.1 / 1 / 5 / 10 mm in 24 h: LightGBM, small and heavily
regularised, because a few hundred cases is not much. A threshold with too
few wet cases keeps the consensus fraction instead (said so in the metrics).

Promotion: fit on the older cases, score on the newest `holdout_fraction`,
which the model never saw. A candidate is promoted only if its mean Brier
score beats raw ECMWF *and* the current production model on that holdout,
then refitted on everything. Every attempt is stored with its scores, and a
promoted model's artefact is never overwritten.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nevis_forecast.config import Settings
from nevis_forecast.timeutil import utcnow

from . import features as F

log = logging.getLogger(__name__)
QLEVELS = np.linspace(0, 1, 101)


@dataclass
class MosModel:
    version: str
    columns: list[str]
    thresholds: list[float]
    q_fc: np.ndarray = field(default_factory=lambda: np.array([]))
    q_obs: np.ndarray = field(default_factory=lambda: np.array([]))
    boosters: dict = field(default_factory=dict)        # threshold → LightGBM booster, or None
    notes: dict = field(default_factory=dict)
    # The models its consensus is made of (None: every logged model).
    consensus: list[str] | None = None

    # -- fit ------------------------------------------------------------------

    @classmethod
    def fit(cls, cases: pd.DataFrame, s: Settings, version: str) -> "MosModel":
        cols = F.feature_columns(s)
        m = cls(version, cols, list(s.mos.thresholds_mm))
        ok = cases.dropna(subset=["observed", "qpf_median"])
        m.q_fc = np.quantile(ok["qpf_median"], QLEVELS)
        m.q_obs = np.quantile(ok["observed"], QLEVELS)
        import lightgbm as lgb

        X = ok.reindex(columns=cols).astype(float)
        for t in m.thresholds:
            y = (ok["observed"] >= t).astype(int)
            if y.sum() < s.mos.min_class_cases or (len(y) - y.sum()) < s.mos.min_class_cases:
                m.boosters[t] = None
                m.notes[f"{t:g}"] = f"only {int(y.sum())} cases ≥ {t:g} mm: consensus fraction used"
                continue
            params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 7, "min_data_in_leaf": 15,
                      "lambda_l2": 5.0, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
                      "verbose": -1, "seed": 7, "deterministic": True, "force_col_wise": True,
                      # one per core otherwise, on a shared server
                      "num_threads": 2}
            m.boosters[t] = lgb.train(params, lgb.Dataset(X, y), num_boost_round=150)
        return m

    # -- predict --------------------------------------------------------------

    def amount(self, consensus: np.ndarray) -> np.ndarray:
        c = np.asarray(consensus, dtype=float)
        out = np.interp(c, self.q_fc, self.q_obs)
        # Beyond the training range, keep the ratio at the top quantile.
        top = self.q_fc[-1]
        over = c > top
        if over.any() and top > 0:
            out[over] = c[over] * (self.q_obs[-1] / top)
        return np.where(np.isfinite(c), out, np.nan)

    def probs(self, X: pd.DataFrame) -> dict[float, np.ndarray]:
        Xc = X.reindex(columns=self.columns).astype(float)
        out = {}
        for t in self.thresholds:
            b = self.boosters.get(t)
            if b is None:
                out[t] = Xc[f"frac_ge_{t:g}"].to_numpy()
            else:
                out[t] = b.predict(Xc)
            # Exceedance chances must not rise with the threshold.
        prev = None
        for t in sorted(out):
            if prev is not None:
                out[t] = np.minimum(out[t], out[prev])
            prev = t
        return out

    def prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """The consensus features as this model was trained on them: a model
        logged since (AROME) must not shift the shares."""
        if not self.consensus:
            return X
        keep = [c for c in ("wind_u", "wind_v", "rh", "msl_tend", "persist", "observed") if c in X]
        X = X.reindex(columns=[f"qpf_{m}" for m in self.consensus] + keep)
        return F.add_derived(X, self.consensus, self.thresholds)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self.prepare(X)
        df = pd.DataFrame(index=X.index)
        df["amount_mm"] = self.amount(X["qpf_median"].to_numpy())
        for t, p in self.probs(X).items():
            df[f"p_ge_{t:g}"] = p
        return df

    # -- storage --------------------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"{path} exists: artefacts are never overwritten")
        with path.open("wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path) -> "MosModel":
        with Path(path).open("rb") as fh:
            return pickle.load(fh)


# -- evaluation ------------------------------------------------------------------

def brier(p: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(p) & np.isfinite(y)
    return float(np.mean((p[ok] - y[ok]) ** 2)) if ok.any() else float("nan")


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 5) -> list[dict]:
    """Forecast chance vs. how often it happened, in equal-width bins."""
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if sel.any():
            out.append({"bin": [round(float(a), 2), round(float(b), 2)], "n": int(sel.sum()),
                        "forecast": round(float(p[sel].mean()), 3), "observed": round(float(y[sel].mean()), 3)})
    return out


def score(model: MosModel | None, test: pd.DataFrame, s: Settings) -> dict:
    """Scores on a holdout: the model (if any), raw ECMWF, raw consensus."""
    y_amt = test["observed"].to_numpy()
    prim = f"qpf_{s.mos.primary_model}"
    out = {"n": int(len(test)), "thresholds": {}}
    pred = model.predict(test) if model is not None else None
    for t in s.mos.thresholds_mm:
        y = (y_amt >= t).astype(float)
        row = {"base_rate": round(float(y.mean()), 3),
               "brier_ecmwf": brier((test[prim].to_numpy() >= t).astype(float) if prim in test else np.full(len(y), np.nan), y),
               "brier_consensus": brier(test[f"frac_ge_{t:g}"].to_numpy(), y)}
        if pred is not None:
            row["brier_mos"] = brier(pred[f"p_ge_{t:g}"].to_numpy(), y)
        out["thresholds"][f"{t:g}"] = {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in row.items()}
    for name, col in (("ecmwf", prim), ("consensus", "qpf_median")):
        if col in test:
            f = test[col].to_numpy()
            ok = np.isfinite(f)
            out[f"mae_{name}"] = round(float(np.abs(f[ok] - y_amt[ok]).mean()), 3) if ok.any() else None
    if pred is not None:
        out["mae_mos"] = round(float(np.nanmean(np.abs(pred["amount_mm"].to_numpy() - y_amt))), 3)
        rel_t = 1.0 if 1.0 in s.mos.thresholds_mm else s.mos.thresholds_mm[0]
        out["reliability"] = {
            "threshold_mm": rel_t,
            "mos": reliability(pred[f"p_ge_{rel_t:g}"].to_numpy(), (y_amt >= rel_t).astype(float)),
            "consensus": reliability(test[f"frac_ge_{rel_t:g}"].to_numpy(), (y_amt >= rel_t).astype(float)),
        }
    keys = [f"{t:g}" for t in s.mos.thresholds_mm]
    for k in ("brier_mos", "brier_ecmwf", "brier_consensus"):
        vals = [out["thresholds"][t].get(k) for t in keys]
        vals = [v for v in vals if isinstance(v, (int, float)) and np.isfinite(v)]
        out[f"mean_{k}"] = round(float(np.mean(vals)), 4) if vals else None
    return out


# -- the job ----------------------------------------------------------------------

def gate(s: Settings, cases: pd.DataFrame) -> dict:
    m = s.mos
    n = int(cases["observed"].notna().sum()) if not cases.empty else 0
    wet = int((cases["observed"] >= 1.0).sum()) if not cases.empty else 0
    items = [{"name": "complete day-ahead cases", "have": n, "need": m.min_cases},
             {"name": "wet days (≥ 1 mm)", "have": wet, "need": m.min_wet_days}]
    return {"items": items, "open": all(i["have"] >= i["need"] for i in items)}


def train(s: Settings, db, now: datetime | None = None) -> dict:
    """Build cases, gate, fit a candidate, compare, maybe promote. Records
    every attempt."""
    m = s.mos
    now = now or utcnow()
    if not m.enabled:
        return {"status": "disabled"}
    start = now - timedelta(days=m.lookback_days)
    cases = F.build_cases(s, db, start, now).dropna(subset=["observed", "qpf_median"])
    g = gate(s, cases)
    version = f"{m.version_prefix}-{now:%Y%m%dT%H%M}"
    rec = {"version": version, "trained_at": now, "n_cases": int(len(cases)), "promoted": False,
           "path": None, "metrics": {"gate": g}}
    if not g["open"]:
        past = _history(s)
        if past is not None:                             # how it does on days it never saw
            new = cases[cases.index > pd.Timestamp(past[0]["trained_through"], tz="UTC") + pd.Timedelta(days=1)]
            if len(new):
                rec["metrics"]["history"] = {"version": past[1].version, **score(past[1], new, s)}
        rec["reason"] = "pass-through: waiting for data"
        db.insert_mos_model(rec)
        return {"status": "pass_through", "gate": g}
    k = int(len(cases) * (1 - m.holdout_fraction))
    train_c, test_c = cases.iloc[:k], cases.iloc[k:]
    cand = MosModel.fit(train_c, s, version)
    sc = score(cand, test_c, s)
    rec["metrics"].update({"holdout": sc, "notes": cand.notes, "holdout_from": str(test_c.index[0])})
    current = active_model(s, db)
    cur_brier = score(current, test_c, s).get("mean_brier_mos") if current is not None else None
    rec["metrics"]["current_model_brier"] = cur_brier
    beats_ecmwf = sc["mean_brier_mos"] is not None and (sc["mean_brier_ecmwf"] is None or sc["mean_brier_mos"] < sc["mean_brier_ecmwf"])
    beats_current = cur_brier is None or sc["mean_brier_mos"] < cur_brier
    if beats_ecmwf and beats_current:
        final = MosModel.fit(cases, s, version)       # refit on everything once it has earned it
        final.notes = cand.notes
        path = Path(m.models_dir) / f"{version}.pkl"
        final.save(path)
        rec.update({"promoted": True, "path": str(path), "reason": "beats raw ECMWF and the current model on held-out days"})
    else:
        why = [] if beats_ecmwf else ["does not beat raw ECMWF"]
        why += [] if beats_current else ["does not beat the current model"]
        rec["reason"] = "not promoted: " + "; ".join(why) + " on held-out days"
    db.insert_mos_model(rec)
    return {"status": "promoted" if rec["promoted"] else "kept", "version": version, "reason": rec["reason"],
            "mean_brier_mos": sc["mean_brier_mos"], "mean_brier_ecmwf": sc["mean_brier_ecmwf"]}


def _history(s: Settings):
    from . import history

    return history.load(s)


def active_model(s: Settings, db) -> MosModel | None:
    """The promoted model; until there is one, the one trained on past years."""
    own = promoted_model(s, db)
    if own is not None:
        return own
    past = _history(s)
    return past[1] if past else None


def promoted_model(s: Settings, db) -> MosModel | None:
    try:
        row = db.active_mos_model()
    except Exception:
        return None
    if not row or not row.get("path") or not Path(row["path"]).exists():
        return None
    try:
        return MosModel.load(Path(row["path"]))
    except Exception as e:
        log.warning("MOS model %s unreadable: %s", row.get("version"), e)
        return None


def forecast_now(s: Settings, db, now: datetime | None = None, start: datetime | None = None) -> dict | None:
    """The next 24 h (or the 24 h from `start`): corrected, or None."""
    model = active_model(s, db)
    if model is None:
        return None
    X = F.current(s, db, now or utcnow(), start)
    if X is None or not np.isfinite(X["qpf_median"].iloc[0]):
        return None
    if model.consensus and (model.prepare(X)["qpf_n"].iloc[0] < 3
                            or not np.isfinite(X[f"qpf_{s.mos.primary_model}"].iloc[0])):
        return None                                      # too little of what it was trained on
    p = model.predict(X).iloc[0]
    amount = X["qpf_median"].iloc[0] if model.consensus else p["amount_mm"]
    return {"version": model.version, "amount_mm": round(float(amount), 1), "amount_corrected": not model.consensus,
            "probs": {f"{t:g}": round(float(p[f"p_ge_{t:g}"]), 3) for t in model.thresholds},
            "raw_median_mm": round(float(X["qpf_median"].iloc[0]), 1)}



def chances(s: Settings, db, now: datetime | None = None) -> dict | None:
    """The corrected chances the page shows: the next 24 h, and tomorrow (local
    midnight to midnight). Not further out: the skill is gone by day three."""
    now = now or utcnow()
    nxt = forecast_now(s, db, now)
    if nxt is None:
        return None
    day = pd.Timestamp(now).tz_convert(s.site.timezone).normalize() + pd.DateOffset(days=1)
    tom = forecast_now(s, db, now, day.tz_convert("UTC"))
    return {"version": nxt["version"], "next_24h": nxt["probs"],
            "days": {str(day.date()): tom["probs"]} if tom else {}}
