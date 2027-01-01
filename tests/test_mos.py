"""Phase 2 MOS on a synthetic history with known faults: every model
under-forecasts (~60% of what falls), and easterly days are wetter than
westerly ones. The model must learn both, beat raw ECMWF on held-out days,
stay in pass-through until the gate opens, and never replace a better model."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nevis_forecast.config import load_settings
from nevis_forecast.mos import features as F
from nevis_forecast.mos import model as M

S0 = load_settings(Path(__file__).resolve().parents[1] / "config" / "beach" / "settings.yaml")
MODELS = S0.forecast_models()
END = datetime(2027, 6, 1, 13, tzinfo=UTC)


class SynthDB:
    def __init__(self, days=300, seed=3):
        rng = np.random.default_rng(seed)
        self.end = END
        start = END - timedelta(days=days)
        hours = pd.date_range(start, END + timedelta(days=3), freq="h", tz="UTC")   # forecasts run past END
        n = len(hours)
        # Weather regimes lasting ~2 days: wind from the east (wet) or west (dry).
        regime = np.repeat(rng.integers(0, 2, n // 48 + 2), 48)[:n]
        wind_from = np.where(regime == 1, 90.0, 270.0) + rng.normal(0, 20, n)
        wet = rng.random(n) < np.where(regime == 1, 0.12, 0.04)
        true = np.where(wet, rng.gamma(0.8, 2.5, n), 0.0)
        self.hourly = pd.DataFrame({"hour_end": hours, "value": true, "complete": True})
        rows = {(m, v): [] for m in MODELS for v in ("precipitation", "wind_speed_10m", "wind_direction_10m",
                                                     "relative_humidity_2m", "pressure_msl")}
        self.runs = []
        for d in range(days + 1):
            f = start + timedelta(days=d, hours=11, minutes=7)          # fetched before each 12 UTC issue
            i0 = hours.searchsorted(f)
            for mi, m in enumerate(MODELS):
                rid = len(self.runs) + 1
                self.runs.append({"run_id": rid, "model": m, "fetched_at": f})
                for k in range(1, 49):
                    i = i0 + k
                    if i >= n:
                        break
                    vt = hours[i]
                    rows[(m, "precipitation")].append((f, vt, true[i] * 0.6 * rng.lognormal(0, 0.3), rid))
                    rows[(m, "wind_speed_10m")].append((f, vt, 6.0, rid))
                    rows[(m, "wind_direction_10m")].append((f, vt, wind_from[i], rid))
                    rows[(m, "relative_humidity_2m")].append((f, vt, 80 if regime[i] else 65, rid))
                    rows[(m, "pressure_msl")].append((f, vt, 1015 - 3 * regime[i], rid))
        self.fc = {k: pd.DataFrame(v, columns=["fetched_at", "valid_time", "value", "run_id"]) for k, v in rows.items()}
        self.models = []

    def load_obs_hourly(self, key, start, end):
        h = self.hourly
        end = min(pd.Timestamp(end), pd.Timestamp(self.end))         # nothing observed after END
        return h[(h["hour_end"] > pd.Timestamp(start)) & (h["hour_end"] <= end)].reset_index(drop=True)

    def load_forecast_values_near(self, model, variable, start, end, hour_utc, lookback_h=7):
        df = self.fc[(model, variable)]
        return df[(df["fetched_at"] >= pd.Timestamp(start)) & (df["fetched_at"] < pd.Timestamp(end))][["fetched_at", "valid_time", "value"]]

    def latest_runs(self, models):
        out = {}
        for r in self.runs:
            if r["model"] in models:
                out[r["model"]] = r
        return list(out.values())

    def run_values(self, ids, variables):
        parts = []
        for (m, v), df in self.fc.items():
            if v in variables:
                parts.append(df[df["run_id"].isin(ids)].assign(variable=v))
        return pd.concat(parts)[["run_id", "valid_time", "variable", "value"]]

    def insert_mos_model(self, row):
        self.models.append(row)

    def active_mos_model(self):
        p = [m for m in self.models if m["promoted"]]
        return p[-1] if p else None


@pytest.fixture(scope="module")
def db():
    return SynthDB()


def settings(tmp_path):
    s = S0.model_copy(deep=True)
    s.mos.models_dir = str(tmp_path / "mos")
    return s


def test_cases_use_only_runs_before_the_issue_and_carry_the_features(db, tmp_path):
    s = settings(tmp_path)
    c = F.build_cases(s, db, END - timedelta(days=60), END)
    assert len(c) >= 55 and (c.index.hour == 12).all()
    assert c["qpf_n"].max() == len(MODELS)
    assert np.isfinite(c[["wind_u", "rh", "msl_tend", "persist"]]).all().all()
    east = c[c["wind_u"] < 0]                                    # wind toward the west = from the east
    assert east["observed"].mean() > c[c["wind_u"] > 0]["observed"].mean()


def test_pass_through_until_the_gate_opens(db, tmp_path):
    s = settings(tmp_path)
    s.mos.min_cases = 10_000
    out = M.train(s, db, END)
    assert out["status"] == "pass_through" and not db.models[-1]["promoted"]
    assert M.forecast_now(s, db, END) is None


def test_learns_the_bias_beats_ecmwf_and_is_promoted(tmp_path):
    db = SynthDB()
    s = settings(tmp_path)
    out = M.train(s, db, END)
    assert out["status"] == "promoted", out
    assert out["mean_brier_mos"] < out["mean_brier_ecmwf"]
    rec = db.models[-1]
    assert Path(rec["path"]).exists() and rec["metrics"]["holdout"]["n"] > 50
    assert rec["metrics"]["holdout"]["mae_mos"] < rec["metrics"]["holdout"]["mae_consensus"]
    # Quantile mapping corrects the 60% under-forecast upward.
    model = M.active_model(s, db)
    assert model.amount(np.array([6.0]))[0] > 7.5
    fresh = db.runs[-1]["fetched_at"] + timedelta(hours=1)    # an hour after the newest run
    fc = M.forecast_now(s, db, fresh)
    assert fc is not None and set(fc["probs"]) == {"0.1", "1", "5", "10"}
    assert fc["probs"]["0.1"] >= fc["probs"]["1"] >= fc["probs"]["5"] >= fc["probs"]["10"]
    # Retraining on the same data cannot beat itself: kept, not replaced.
    again = M.train(s, db, END + timedelta(minutes=1))
    assert again["status"] == "kept" and M.active_model(s, db).version == model.version


def test_artefacts_are_never_overwritten(tmp_path):
    m = M.MosModel("v", [], [1.0])
    p = tmp_path / "v.pkl"
    m.save(p)
    with pytest.raises(FileExistsError):
        m.save(p)


def test_mqtt_publishes_corrected_mode(tmp_path):
    from nevis_forecast.publish.mqtt import build_state

    fc = {"median_mm": 4.2, "models": 6, "mode": "corrected", "version": "mos-v1-x", "probs": {"1": 0.6},
          "raw_median_mm": 2.5}
    st = build_state(None, S0, None, fc)
    assert st["state"]["forecast_24h_mode"] == "corrected" and st["state"]["forecast_rain_24h"] == 4.2
    assert "bias-corrected" in st["attributes"]["forecast_rain_24h"] and st["attributes"]["chance_24h"] == {"1": 0.6}


def test_stored_metrics_are_plain_json(tmp_path):
    import json

    db = SynthDB(seed=5)
    M.train(settings(tmp_path), db, END)
    json.dumps(db.models[-1]["metrics"])                       # raises on numpy types


def test_a_model_run_every_six_hours_stays_in_home_assistants_totals():
    """AROME is stored once per run. Six hours on it is still its newest, and
    the 24 h total must not swing as it comes and goes; a dead model drops out."""
    from nevis_forecast.publish.mqtt import extras_from_db
    from nevis_forecast.timeutil import utcnow

    now = utcnow()
    age = {1: 0.5, 2: 6.5, 3: 30}                        # run id: hours since it was fetched
    mm = {1: 0.0, 2: 1.0, 3: 9.0}

    class DB:
        def latest_catchment(self):
            return None

        def latest_runs(self, models):
            return [{"run_id": k, "model": f"m{k}", "fetched_at": now - timedelta(hours=a)} for k, a in age.items()]

        def run_values(self, ids, variables):
            t = pd.date_range(pd.Timestamp(now).ceil("h"), periods=48, freq="h")
            return pd.concat([pd.DataFrame({"run_id": i, "variable": "precipitation", "valid_time": t, "value": mm[i]})
                              for i in ids])

        def active_mos_model(self, *a):
            return None

    _, fc, _, _ = extras_from_db(S0, DB())()
    assert fc["models"] == 2 and fc["median_mm"] == 12.0


class NevisDB(SynthDB):
    """Live runs as Nevis stores them: 5 global models plus AROME."""

    def __init__(self, mm=6.0, drop=()):
        super().__init__(days=3)
        self.now = END
        self.hours = pd.date_range(pd.Timestamp(END).floor("h"), periods=73, freq="h")
        self.mm, self.drop = mm, drop

    def latest_runs(self, models):
        return [{"run_id": m, "model": m, "fetched_at": self.now - timedelta(minutes=20)} for m in models if m not in self.drop]

    def run_values(self, ids, variables):
        v = {"precipitation": self.mm / 24, "wind_speed_10m": 7.0, "wind_direction_10m": 90.0,
             "relative_humidity_2m": 78.0, "pressure_msl": 1014.0}
        return pd.concat([pd.DataFrame({"run_id": i, "valid_time": self.hours, "variable": k,
                                        "value": 9.0 if i == "arome_antilles" and k == "precipitation" else v[k]})
                          for i in ids for k in variables if k in v])


def nevis():
    return load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")


def test_the_past_years_model_gives_chances_at_nevis_only():
    wet, dry = M.chances(nevis(), NevisDB(12.0), END), M.chances(nevis(), NevisDB(0.0), END)
    p = wet["next_24h"]
    assert set(p) == {"0.1", "1", "5", "10"} and p["0.1"] >= p["1"] >= p["5"] >= p["10"]
    assert p["1"] > dry["next_24h"]["1"] + 0.2
    assert list(wet["days"]) == ["2027-06-02"]                    # tomorrow, local; END is 1 June 09:00
    assert M.chances(S0, NevisDB(12.0), END) is None              # Beach
    s = nevis()
    s.mos.use_history = False
    assert M.chances(s, NevisDB(12.0), END) is None


def test_the_past_years_model_leaves_amounts_alone_and_ignores_arome():
    fc = M.forecast_now(nevis(), NevisDB(12.0), END)
    assert fc["amount_corrected"] is False and fc["amount_mm"] == fc["raw_median_mm"] == 12.0
    assert fc["probs"] == M.forecast_now(nevis(), NevisDB(12.0, drop=("arome_antilles",)), END)["probs"]
    # Too few of the models it learned from: no chance rather than a guess.
    assert M.forecast_now(nevis(), NevisDB(12.0, drop=("ecmwf_ifs025",)), END) is None
    assert M.forecast_now(nevis(), NevisDB(12.0, drop=("gfs_seamless", "icon_seamless", "ukmo_seamless")), END) is None


def test_a_promoted_model_replaces_the_past_years_one(tmp_path):
    s = settings(tmp_path)
    s.site.latitude, s.site.longitude = 17.15, -62.6
    db = SynthDB()
    s.mos.min_cases = 10_000
    assert M.train(s, db, END)["status"] == "pass_through"
    assert db.models[-1]["metrics"]["history"]["n"] > 50          # scored on stored cases meanwhile
    assert M.active_model(s, db).version == "history-v1"
    s.mos.min_cases = 180
    assert M.train(s, db, END)["status"] == "promoted"
    assert M.active_model(s, db).version.startswith("mos-v1")
