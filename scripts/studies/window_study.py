"""Forecast window-size study (Nevis, 20 Dec 2026). READ-ONLY.

Question: over what time window (1, 3, 6, 12, 24 h) and what area (PEAK at
the gauge, or anywhere within 1, 5, 10, 20 km) does a day-ahead forecast of
"any rain >= 0.2 mm" carry real skill at Nevis, and does PEAK beat the global
models and climatology there?

Uses only what is already stored: obs_hourly (WU gauges), forecast_run /
forecast_value (Open-Meteo models at the house point) and wrf_field (PEAK's
1 km maps). Only SELECTs. Nothing is rerun.

Run in WSL from ~/nevis-forecast with NEVIS_DSN set:
    python3 window_study.py                 # prints the tables
    python3 window_study.py --json out.json # also writes the full numbers
    python3 window_study.py --synthetic     # self-test, no database
"""
from __future__ import annotations

import argparse
import warnings
import gzip
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

TZ_H = -4                       # Nevis local time (AST), no DST
THR = 0.2                       # mm, "any rain"
ISSUE_UTC = 12                  # day-ahead issue time, 08:00 local (same as the gate)
LENGTHS = (1, 3, 6, 12, 24)
RADII_KM = (0, 1, 5, 10, 20)    # 0 = PEAK at the gauge (bilinear)
COTTAGE = (17.121, -62.597)
GAUGES = ("pws4_rain_today", "pws3_rain_today", "pws2_rain_today", "pws_rain_today")
TARGET_GAUGE = "pws4_rain_today"
SINCE = "2026-11-10"
BOOT = 1000
RNG = np.random.default_rng(1)
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- loading

def load(dsn: str) -> dict:
    import psycopg
    from psycopg.rows import dict_row
    d = {}
    with psycopg.connect(dsn) as c:
        c.read_only = True
        with c.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT o.key, o.hour_end, o.value, (o.complete AND f.qc IS NULL) AS ok
                FROM obs_hourly o LEFT JOIN (
                    SELECT key, hour_end, string_agg(flag, ',') qc FROM obs_qc_flag GROUP BY key, hour_end) f
                USING (key, hour_end)
                WHERE o.key = ANY(%s) AND o.hour_end > %s""", (list(GAUGES), SINCE))
            d["obs"] = pd.DataFrame(cur.fetchall(), columns=["key", "hour_end", "value", "ok"])
            cur.execute("""
                SELECT r.model, r.fetched_at, v.valid_time, v.value
                FROM forecast_run r JOIN forecast_value v USING (run_id)
                WHERE v.variable = 'precipitation' AND r.fetched_at > %s
                  AND r.latitude BETWEEN 16.5 AND 18 AND r.longitude BETWEEN -63.5 AND -62
                  AND EXTRACT(HOUR FROM r.fetched_at) BETWEEN 3 AND 12
                  AND v.valid_time > r.fetched_at + INTERVAL '10 hours'
                  AND v.valid_time <= r.fetched_at + INTERVAL '50 hours'""", (SINCE,))
            d["fc"] = pd.DataFrame(cur.fetchall(), columns=["model", "fetched_at", "valid_time", "value"])
            cur.execute("SELECT cycle, issued_at, model, bounds, step_deg, shape, valid_end, rain_u8, detail "
                        "FROM wrf_field WHERE cycle >= %s ORDER BY cycle", (SINCE,))
            d["wrf"] = cur.fetchall()
    for k, cols in (("obs", ["hour_end"]), ("fc", ["fetched_at", "valid_time"])):
        for col in cols:
            d[k][col] = pd.to_datetime(d[k][col], utc=True)
    return d


def decode_wrf(row: dict) -> dict:
    n, m = row["shape"]
    t = [pd.Timestamp(x).tz_convert("UTC") if pd.Timestamp(x).tzinfo else pd.Timestamp(x, tz="UTC")
         for x in row["valid_end"]]
    code = np.frombuffer(gzip.decompress(bytes(row["rain_u8"])), dtype="uint8").reshape(len(t), n, m)
    rain = (code.astype("float32") / 254) ** 2 * 100
    rain[code == 255] = np.nan
    b = row["bounds"] if isinstance(row["bounds"], dict) else json.loads(row["bounds"])
    return {"cycle": pd.Timestamp(row["cycle"]).tz_convert("UTC"), "issued": pd.Timestamp(row["issued_at"]).tz_convert("UTC"),
            "model": row["model"], "t": pd.DatetimeIndex(t), "rain": rain, "b": b, "step": float(row["step_deg"]),
            "detail": row.get("detail")}


# ---------------------------------------------------------------- helpers

def local_day_hours(day: pd.Timestamp) -> pd.DatetimeIndex:
    """UTC hour-ends of local calendar day `day` (date, local)."""
    start = pd.Timestamp(day.date(), tz="UTC") - pd.Timedelta(hours=TZ_H)   # local 00:00 in UTC
    return pd.date_range(start + pd.Timedelta(hours=1), periods=24, freq="h")


def window_slices(L: int) -> list[tuple[int, int]]:
    return [(a, a + L) for a in range(0, 24, L)]


def slot_name(L: int, a: int) -> str:
    if L == 6:
        return {0: "night 0-6", 6: "morning 6-12", 12: "afternoon 12-18", 18: "evening 18-24"}[a]
    return f"{a:02d}-{a + L:02d}"


def disc_weights(f: dict, lat: float, lon: float, r_km: float):
    b, s = f["b"], f["step"]
    n, m = f["rain"].shape[1:]
    lats = b["lat_max"] - s * np.arange(n)
    lons = b["lon_min"] + s * np.arange(m)
    dy = (lats[:, None] - lat) * 111.2
    dx = (lons[None, :] - lon) * 111.2 * math.cos(math.radians(lat))
    d = np.hypot(dy, dx)
    if r_km == 0:
        y = (b["lat_max"] - lat) / s
        x = (lon - b["lon_min"]) / s
        i, j = min(int(y), n - 2), min(int(x), m - 2)
        ty, tx = y - i, x - j
        w = np.zeros((n, m))
        w[i, j], w[i, j + 1], w[i + 1, j], w[i + 1, j + 1] = (1 - ty) * (1 - tx), (1 - ty) * tx, ty * (1 - tx), ty * tx
        return w, None
    mask = d <= max(r_km, 0.75)
    return None, mask


def logit_fit(x: np.ndarray, y: np.ndarray, l2: float = 1.0):
    """1-feature logistic regression, Newton steps, light ridge."""
    X = np.c_[np.ones_like(x), x]
    w = np.zeros(2)
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * np.r_[0, w[1]]
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.diag([1e-6, 1])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def lodo(df: pd.DataFrame, col: str, fn) -> np.ndarray:
    """Leave-one-day-out: fit on other days, predict this day."""
    out = np.full(len(df), np.nan)
    days = df["day"].to_numpy()
    for d in np.unique(days):
        tr, te = days != d, days == d
        out[te] = fn(df.loc[tr], df.loc[te], col)
    return out


def cal_logit(tr, te, col):
    x, y = tr[col].to_numpy(float), tr["y"].to_numpy(float)
    ok = ~np.isnan(x)
    if ok.sum() < 10 or y[ok].min() == y[ok].max():
        return np.full(len(te), y.mean() if len(y) else np.nan)
    w = logit_fit(x[ok], y[ok])
    xt = te[col].to_numpy(float)
    return 1 / (1 + np.exp(-(w[0] + w[1] * xt)))


def clim(tr, te, col):
    k = 5.0
    p0 = tr["y"].mean()
    g = tr.groupby("slot")["y"].agg(["sum", "count"])
    s = te["slot"].map(g["sum"]).fillna(0).to_numpy()
    n = te["slot"].map(g["count"]).fillna(0).to_numpy()
    return (s + k * p0) / (n + k)


def contingency(y: np.ndarray, f: np.ndarray) -> dict:
    a = int(((f == 1) & (y == 1)).sum()); b = int(((f == 1) & (y == 0)).sum())
    c = int(((f == 0) & (y == 1)).sum()); d = int(((f == 0) & (y == 0)).sum())
    n = a + b + c + d
    pod = a / (a + c) if a + c else None
    far = b / (a + b) if a + b else None
    bias = (a + b) / (a + c) if a + c else None
    csi = a / (a + b + c) if a + b + c else None
    exp = ((a + b) * (a + c) + (c + d) * (b + d)) / n if n else 0
    hss = (a + d - exp) / (n - exp) if n and n != exp else None
    return {"pod": pod, "far": far, "bias": bias, "csi": csi, "hss": hss}


def bss(y, p, pc):
    b = np.mean((p - y) ** 2); bc = np.mean((pc - y) ** 2)
    return 1 - b / bc if bc > 0 else None


def boot_diff(df, y, p1, p2, pc, n=BOOT):
    days = df["day"].to_numpy(); ud = np.unique(days)
    idx = {d: np.where(days == d)[0] for d in ud}
    out = []
    for _ in range(n):
        pick = np.concatenate([idx[d] for d in RNG.choice(ud, len(ud))])
        b1 = bss(y[pick], p1[pick], pc[pick]); b2 = bss(y[pick], p2[pick], pc[pick])
        if b1 is not None and b2 is not None:
            out.append(b1 - b2)
    return (float(np.percentile(out, 5)), float(np.percentile(out, 95))) if out else (None, None)


# ---------------------------------------------------------------- building cases

def build(d: dict, target: str, lead: str) -> tuple[pd.DataFrame, dict]:
    """One row per (issue day, window length, window slot)."""
    obs = d["obs"]
    o = {k: g.set_index("hour_end").sort_index() for k, g in obs.groupby("key")}
    if TARGET_GAUGE not in o:
        raise SystemExit("no cottage observations")
    fc = d["fc"]
    models = sorted(m for m in fc["model"].unique() if not str(m).startswith(("wrf", "exp")))
    fruns = {m: g for m, g in fc.groupby("model") if m in models}
    wrf = sorted(d["wrf_dec"], key=lambda f: f["issued"])
    first = o[TARGET_GAUGE].index.min().normalize()
    last = o[TARGET_GAUGE].index.max().normalize()
    rows = []
    info = {"models": models, "peak_cycles_used": set(), "peak_physics": {}}
    weights = None
    for issue_day in pd.date_range(first, last, freq="D"):
        issue = issue_day + pd.Timedelta(hours=ISSUE_UTC)
        local_issue_day = (issue + pd.Timedelta(hours=TZ_H)).normalize().tz_localize(None)
        target_day = local_issue_day + pd.Timedelta(days=1 if lead == "tomorrow" else 0)
        hrs = local_day_hours(pd.Timestamp(target_day))
        if lead == "today":
            usable_from = int(((issue - hrs[0] + pd.Timedelta(hours=1)) / pd.Timedelta(hours=1)))  # hours already begun
        else:
            usable_from = 0
        # observations
        def obs_win(key, h):
            if key not in o:
                return None
            s = o[key].reindex(h)
            if s["ok"].isna().any() or not s["ok"].astype(bool).all() or s["value"].isna().any():
                return None
            return float(s["value"].sum())
        # global model run per model: latest fetched <= issue
        mvals = {}
        for m, g in fruns.items():
            g2 = g[g["fetched_at"] <= issue]
            if g2.empty:
                continue
            fa = g2["fetched_at"].max()
            if issue - fa > pd.Timedelta(hours=8):
                continue
            s = g2[g2["fetched_at"] == fa].set_index("valid_time")["value"]
            mvals[m] = s
        # PEAK: newest cycle issued <= issue
        cand = [f for f in wrf if f["issued"] <= issue and issue - f["issued"] < pd.Timedelta(hours=30)]
        f = cand[-1] if cand else None
        if f is not None:
            info["peak_cycles_used"].add(str(f["cycle"]))
            if weights is None or weights[0] is not f["b"]:
                wts = {r: disc_weights(f, *COTTAGE, r) for r in RADII_KM}
                weights = (f["b"], wts)
            wts = weights[1]
            det = f.get("detail") or {}
            if isinstance(det, str):
                det = json.loads(det)
            info["peak_physics"][str(f["cycle"].date())] = (det or {}).get("physics") or (det or {}).get("experiment") or "?"
        for L in LENGTHS:
            for a, b_ in window_slices(L):
                if a < usable_from:
                    continue
                h = hrs[a:b_]
                ob = obs_win(TARGET_GAUGE, h)
                if target == "any Nevis gauge":
                    vals = [obs_win(k, h) for k in GAUGES]
                    vals = [v for v in vals if v is not None]
                    if ob is None or len(vals) < 2:
                        continue
                    ob = max(vals)
                if ob is None:
                    continue
                row = {"day": str(target_day.date()), "L": L, "slot": slot_name(L, a), "obs": ob, "y": float(ob >= THR)}
                for m, s in mvals.items():
                    v = s.reindex(h)
                    row[m] = float(v.sum()) if v.notna().all() else np.nan
                if f is not None and set(h).issubset(set(f["t"])):
                    k = [f["t"].get_loc(t) for t in h]
                    tot = np.nansum(f["rain"][k], axis=0)
                    for r in RADII_KM:
                        w, mask = wts[r]
                        if r == 0:
                            row["PEAK@gauge"] = float((tot * w).sum())
                        else:
                            row[f"PEAK {r}km frac"] = float((tot[mask] >= THR).mean())
                            row[f"PEAK {r}km max"] = float(tot[mask].max())
                else:
                    row["PEAK@gauge"] = np.nan
                rows.append(row)
    df = pd.DataFrame(rows)
    info["peak_cycles_used"] = len(info["peak_cycles_used"])
    return df, info


# ---------------------------------------------------------------- scoring

def score(df: pd.DataFrame, models: list[str]) -> tuple[list[dict], dict]:
    out, best = [], {}
    peak_cols = ["PEAK@gauge"] + [f"PEAK {r}km frac" for r in RADII_KM if r]
    for L in LENGTHS:
        sub = df[df["L"] == L].copy()
        # common sample: PEAK present and every global model with >=80% coverage present
        keep = [m for m in models if sub[m].notna().mean() >= 0.8] if len(sub) else []
        sub = sub.dropna(subset=["PEAK@gauge"] + keep)
        if len(sub) < 10 or sub["y"].nunique() < 2:
            out.append({"L": L, "n": len(sub), "note": "too few cases"})
            continue
        sub = sub.reset_index(drop=True)
        y = sub["y"].to_numpy()
        pc = lodo(sub, "y", clim)
        sub["consensus"] = np.mean([(sub[m] >= THR).astype(float) for m in keep], axis=0)
        res = {"L": L, "n": int(len(sub)), "days": int(sub["day"].nunique()), "base_rate": float(y.mean()),
               "models_in_sample": keep, "rows": {}}
        res["rows"]["climatology"] = {"bss_cal": 0.0, "hss": 0.0}
        cand = {m: ("log", m) for m in keep}
        cand["global consensus"] = ("frac", "consensus")
        for c in peak_cols:
            cand[c] = ("log" if c == "PEAK@gauge" else "frac", c)
        for name, (kind, col) in cand.items():
            x = sub[col].to_numpy(float)
            sub["_x"] = np.log1p(np.maximum(x, 0)) if kind == "log" else x
            pcal = lodo(sub, "_x", cal_logit)
            yes = (x >= THR) if kind == "log" else (x >= 0.5)
            r = contingency(y, yes.astype(int))
            r["bss_cal"] = bss(y, pcal, pc)
            r["bss_raw"] = bss(y, yes.astype(float), pc) if kind == "log" else bss(y, x, pc)
            r["_p"] = pcal
            res["rows"][name] = r
        # PEAK "any rain within r km" yes/no
        for rk in [r for r in RADII_KM if r]:
            mx = sub[f"PEAK {rk}km max"].to_numpy(float)
            r = contingency(y, (mx >= THR).astype(int))
            res["rows"][f"PEAK {rk}km frac"]["any_within"] = {k: r[k] for k in ("pod", "far", "bias", "hss")}
        # best PEAK vs best global, with day-bootstrap 90% interval
        g_names = keep + ["global consensus"]
        bg = max(g_names, key=lambda k: res["rows"][k]["bss_cal"] if res["rows"][k]["bss_cal"] is not None else -9)
        bp = max(peak_cols, key=lambda k: res["rows"][k]["bss_cal"] if res["rows"][k]["bss_cal"] is not None else -9)
        lo, hi = boot_diff(sub, y, res["rows"][bp]["_p"], res["rows"][bg]["_p"], pc)
        res["peak_vs_global"] = {"best_peak": bp, "best_global": bg,
                                 "diff": res["rows"][bp]["bss_cal"] - res["rows"][bg]["bss_cal"], "ci90": [lo, hi]}
        lo, hi = boot_diff(sub, y, res["rows"][bp]["_p"], pc, pc)
        res["peak_vs_clim_ci90"] = [lo, hi]
        for r in res["rows"].values():
            r.pop("_p", None)
        # by 6 h block
        if L == 6:
            res["by_block"] = {s: {"n": int((sub["slot"] == s).sum()), "base": float(sub.loc[sub["slot"] == s, "y"].mean())}
                               for s in sub["slot"].unique()}
        out.append(res)
    return out, best


def fmt(v, p=2):
    return "  —  " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.{p}f}" if p == 2 else f"{v:.{p}f}"


def report(all_res: dict, info: dict) -> str:
    lines = []
    lines.append(f"models: {info['models']}; PEAK cycles used: {info['peak_cycles_used']}")
    lines.append(f"PEAK physics by cycle: {info['peak_physics']}")
    for key, res in all_res.items():
        lines.append(f"\n### {key}")
        for r in res:
            if "rows" not in r:
                lines.append(f"{r['L']} h: n={r['n']} {r.get('note')}")
                continue
            lines.append(f"\n{r['L']} h windows: n={r['n']} over {r['days']} days, rain in {r['base_rate']:.0%}")
            lines.append("forecast | BSS cal | BSS raw | HSS | POD | FAR | bias")
            for name, s in r["rows"].items():
                lines.append(f"{name} | {fmt(s.get('bss_cal'))} | {fmt(s.get('bss_raw'))} | {fmt(s.get('hss'))} | "
                             f"{fmt(s.get('pod'),2) if s.get('pod') is None else format(s['pod'],'.2f')} | "
                             f"{'—' if s.get('far') is None else format(s['far'],'.2f')} | "
                             f"{'—' if s.get('bias') is None else format(s['bias'],'.2f')}")
                if "any_within" in s:
                    a = s["any_within"]
                    lines.append(f"  any rain within: HSS {fmt(a['hss'])} POD {a['pod'] or 0:.2f} "
                                 f"FAR {a['far'] if a['far'] is not None else float('nan'):.2f} bias {a['bias'] or 0:.2f}")
            pv = r["peak_vs_global"]
            lines.append(f"best PEAK {pv['best_peak']} minus best global {pv['best_global']}: {fmt(pv['diff'])} "
                         f"(90% {fmt(pv['ci90'][0])} to {fmt(pv['ci90'][1])}); best PEAK vs climatology 90% "
                         f"{fmt(r['peak_vs_clim_ci90'][0])} to {fmt(r['peak_vs_clim_ci90'][1])}")
            if "by_block" in r:
                lines.append("blocks: " + "; ".join(f"{k} n={v['n']} rain {v['base']:.0%}" for k, v in r["by_block"].items()))
    return "\n".join(lines)


def synthetic() -> dict:
    """Fake data with a known signal: PEAK gets the rainy day right but the
    hour wrong; globals are noise. Checks the plumbing only."""
    rng = np.random.default_rng(0)
    hours = pd.date_range("2026-11-20 01:00", "2026-12-19 00:00", freq="h", tz="UTC")
    wetday = rng.random(len(hours) // 24 + 2) < 0.4
    p = np.where(wetday[(np.arange(len(hours)) // 24)], 0.25, 0.03)
    obs_v = np.where(rng.random(len(hours)) < p, rng.exponential(1.5, len(hours)), 0.0)
    obs = []
    for k in GAUGES:
        v = obs_v if k == TARGET_GAUGE else np.where(rng.random(len(hours)) < p, 1.0, 0.0)
        obs.append(pd.DataFrame({"key": k, "hour_end": hours, "value": v, "ok": True}))
    obs = pd.concat(obs)
    fcs = []
    for m in ("gfs_seamless", "ecmwf_ifs025"):
        for day in pd.date_range("2026-11-19", "2026-12-18", freq="D", tz="UTC"):
            fa = day + pd.Timedelta(hours=11)
            vt = pd.date_range(fa + pd.Timedelta(hours=11), fa + pd.Timedelta(hours=50), freq="h")
            fcs.append(pd.DataFrame({"model": m, "fetched_at": fa, "valid_time": vt,
                                     "value": np.where(rng.random(len(vt)) < 0.1, 0.5, 0.0)}))
    fc = pd.concat(fcs)
    wrf = []
    b = {"lat_min": 16.98, "lat_max": 17.42, "lon_min": -62.90, "lon_max": -62.38}
    for day in pd.date_range("2026-11-20", "2026-12-18", freq="D", tz="UTC"):
        t = pd.date_range(day + pd.Timedelta(hours=1), periods=54, freq="h")
        idx = np.clip(((t - hours[0]) / pd.Timedelta(hours=1)).astype(int), 0, len(hours) - 1)
        pp = p[idx]
        rain = (rng.random((54, 45, 53)) < pp[:, None, None]).astype("float32") * 1.0
        wrf.append({"cycle": day, "issued": day + pd.Timedelta(hours=11), "model": "wrf_1km", "t": pd.DatetimeIndex(t),
                    "rain": rain, "b": b, "step": 0.01, "detail": {"physics": "synthetic"}})
    return {"obs": obs, "fc": fc, "wrf_dec": wrf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    if a.synthetic:
        d = synthetic()
    else:
        d = load(os.environ["NEVIS_DSN"])
        d["wrf_dec"] = [decode_wrf(r) for r in d.pop("wrf")]
        print(f"loaded obs {len(d['obs'])} rows, forecasts {len(d['fc'])} rows, PEAK maps {len(d['wrf_dec'])}",
              file=sys.stderr)
    all_res, info = {}, None
    for target in ("cottage gauge", "any Nevis gauge"):
        for lead in ("tomorrow", "today"):
            df, info = build(d, target, lead)
            res, _ = score(df, info["models"])
            all_res[f"{target}, {lead} (issued 08:00 local)"] = res
    print(report(all_res, info))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"results": all_res, "info": info}, fh, default=str, indent=1)


if __name__ == "__main__":
    main()
