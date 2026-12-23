"""Upwind-radar test, step 2 (offline). Does rain on the radar upwind of
Nevis add to the combined global forecast, 3-9 h ahead?

    python upwind_test.py DATADIR | --synthetic SIGNAL

Fixed before looking at any result:
  target    any Nevis gauge >= 0.2 mm in the window (at least 2 good gauges)
  issues    every 3 h; windows +0-3 (check), +3-6, +6-9 h
  baseline  logistic on the share of global models with >= 0.2 mm
  added     log1p(100 x mean radar rate, last hour) in the corridor the air
            crosses: upwind, 8 m/s x the window's hours (+/-1 h), 40 km either side,
            direction from the models' 10 m wind (else 80 degrees)
  score     Brier skill against the constant rate, leave-one-day-out;
            days resampled for the 90 % range
  pass      gain >= 0.02 with the 90 % range above zero, at +3-6 or +6-9
"""
import math, sys
import numpy as np, pandas as pd

LAT, LON, SPEED, HALF, THR = 17.15, -62.58, 8.0, 40.0, 0.2
WIN = ((0, 3), (3, 6), (6, 9))


def fit(X, y, l2=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]; w = np.zeros(Z.shape[1]); R = l2 * np.eye(len(w)); R[0, 0] = 1e-6
    for _ in range(40):
        p = 1 / (1 + np.exp(-Z @ w))
        s = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + R, Z.T @ (p - y) + R @ w); w -= s
        if abs(s).max() < 1e-7: break
    return lambda A: 1 / (1 + np.exp(-np.c_[np.ones(len(A)), (A - mu) / sd] @ w))


def lodo(X, y, day):
    out = np.empty(len(y))
    for d in np.unique(day):
        tr = day != d
        out[~tr] = fit(X[tr], y[tr])(X[~tr]) if X.shape[1] else y[tr].mean()
    return out


def geometry(lat_e, lon_e):
    la, lo = (lat_e[1:] + lat_e[:-1]) / 2, (lon_e[1:] + lon_e[:-1]) / 2
    x = (lo[None, :] - LON) * 111.2 * math.cos(math.radians(LAT)); y = (la[:, None] - LAT) * 111.2
    return np.broadcast_to(x, (len(la), len(lo))), np.broadcast_to(y, (len(la), len(lo)))


def corridor(x, y, frm, a, b, speed=SPEED):
    ux, uy = math.sin(math.radians(frm)), math.cos(math.radians(frm))
    along, across = x * ux + y * uy, np.abs(x * uy - y * ux)
    return (along >= max(a - 1, 0) * speed * 3.6) & (along <= (b + 1) * speed * 3.6) & (across <= HALF)


def cases(d):
    obs, fc, R = d["obs"], d["fc"], d["radar"]
    good = obs[obs.ok].pivot_table(index="hour_end", columns="key", values="value")
    pr = fc[(fc.variable == "precipitation") & (fc.provider == "open-meteo")]
    runs = {m: {t: g.set_index("valid_time")["value"] for t, g in gm.groupby("fetched_at")} for m, gm in pr.groupby("model")}
    keys = {m: pd.DatetimeIndex(sorted(r)) for m, r in runs.items()}
    wd = fc[fc.variable == "wind_direction_10m"]
    wd = wd.groupby("valid_time")["value"].apply(lambda v: math.degrees(math.atan2(np.sin(np.radians(v)).mean(), np.cos(np.radians(v)).mean())) % 360) if len(wd) else pd.Series(dtype=float)
    x, y = geometry(R["lat_e"], R["lon_e"]); rt = R["t"]
    rows = []
    for t in pd.date_range(good.index.min().ceil("3h"), good.index.max(), freq="3h"):
        ep = int(t.timestamp()); k = np.where((rt > ep - 3600) & (rt <= ep))[0]
        if len(k) < 4: continue
        with np.errstate(all="ignore"):
            now = np.nanmean(R["rate"][k], 0)
        frm = wd.asof(t) if len(wd) else np.nan
        if not np.isfinite(frm): frm = 80.0
        hist = good.reindex(pd.date_range(t - pd.Timedelta(hours=2), t, freq="h"))
        for a, b in WIN:
            h = pd.date_range(t + pd.Timedelta(hours=a + 1), t + pd.Timedelta(hours=b), freq="h")
            g = good.reindex(h); g = g.loc[:, g.notna().all()]
            if g.shape[1] < 2: continue
            votes = []
            for m, ks in keys.items():
                i = ks.searchsorted(t, side="right") - 1
                if i < 0 or t - ks[i] > pd.Timedelta(hours=6): continue
                v = runs[m][ks[i]].reindex(h)
                if v.notna().all(): votes.append(v.sum() >= THR)
            if len(votes) < 3: continue
            r = {"t": t, "day": (t + pd.Timedelta(hours=a - 4)).date().isoformat(), "win": f"+{a}-{b}", "y": float((g.sum() >= THR).any()),
                 "votes": np.mean(votes), "nmod": len(votes), "wind": frm, "recent": float(np.nanmax(hist.to_numpy()) >= THR) if hist.notna().any().any() else np.nan}
            f = lambda m: np.log1p(100 * np.nanmean(now[m])) if np.isfinite(now[m]).mean() >= 0.5 else np.nan
            r["up"] = f(corridor(x, y, frm, a, b)); r["up_mm_h"] = np.nanmean(now[corridor(x, y, frm, a, b)]) if np.isfinite(r["up"]) else np.nan
            r["down"] = f(corridor(x, y, (frm + 180) % 360, 0, 3))
            for sp in (5, 11): r[f"up_{sp}"] = f(corridor(x, y, frm, a, b, sp))
            r["sea_all"] = f(corridor(x, y, frm, 0, 8)); r["near"] = f(np.hypot(x, y) <= 40)
            rows.append(r)
    return pd.DataFrame(rows)


def compare(df, base, extra, n=2000, seed=1):
    s = df.dropna(subset=base + extra).reset_index(drop=True)
    y, day = s.y.to_numpy(), s.day.to_numpy()
    if len(s) < 40 or y.min() == y.max(): return None
    p0 = lodo(np.empty((len(s), 0)), y, day); p1 = lodo(s[base].to_numpy(float), y, day); p2 = lodo(s[base + extra].to_numpy(float), y, day)
    e0, e1, e2 = [(p - y) ** 2 for p in (p0, p1, p2)]
    ud, inv = np.unique(day, return_inverse=True); S = np.array([np.bincount(inv, e) for e in (e0, e1, e2)])
    pick = np.random.default_rng(seed).integers(0, len(ud), (n, len(ud))); B = S[:, pick].sum(2)
    g = (B[1] - B[2]) / B[0]
    return {"n": len(s), "days": len(ud), "rain": y.mean(), "base": 1 - e1.mean() / e0.mean(), "with": 1 - e2.mean() / e0.mean(),
            "gain": (e1 - e2).mean() / e0.mean(), "lo": np.percentile(g, 5), "hi": np.percentile(g, 95),
            "drop": min((S[1].sum() - S[1][j] - S[2].sum() + S[2][j]) / (S[0].sum() - S[0][j]) for j in range(len(ud)))}


def coverage(R):
    """How far upwind the radar has usable data: share of cells valid in at least half the frames."""
    x, y = geometry(R["lat_e"], R["lon_e"]); ok = np.isfinite(R["rate"][::6]).mean(0) >= 0.5
    for frm in (60, 80, 100):
        print(f"  coverage, wind from {frm}:", {f"+{a}-{b} h": round(float(ok[corridor(x, y, frm, a, b)].mean()), 2) for a, b in WIN})


def report(df):
    print("cases by window:\n", df.groupby("win").agg(n=("y", "size"), rain=("y", "mean"), up_ok=("up", lambda v: v.notna().mean()), models=("nmod", "mean"), wind=("wind", "median")).round(2).to_string())
    tests = [("PRIMARY upwind corridor, on top of the models", ["votes"], ["up"]), ("  corridor at 5 m/s", ["votes"], ["up_5"]), ("  corridor at 11 m/s", ["votes"], ["up_11"]),
             ("  all the sea upwind", ["votes"], ["sea_all"]), ("  within 40 km of Nevis", ["votes"], ["near"]), ("  downwind (should add nothing)", ["votes"], ["down"]),
             ("  upwind, models + rain at the gauges in the last 3 h", ["votes", "recent"], ["up"]), ("  upwind alone, against the constant rate", [], ["up"])]
    for name, base, extra in tests:
        print("\n" + name)
        for w in ("+0-3", "+3-6", "+6-9"):
            r = compare(df[df.win == w], base, extra)
            print(f"  {w} h  " + ("too few cases" if r is None else f"n={r['n']} days={r['days']} rain={r['rain']:.0%}  skill {r['base']:+.3f} -> {r['with']:+.3f}  gain {r['gain']:+.3f} (90% {r['lo']:+.3f} to {r['hi']:+.3f}; without its best day {r['drop']:+.3f})"))
    print("\nrain rate by upwind thirds")
    for w, g in df.dropna(subset=["up"]).groupby("win"):
        q = pd.qcut(g["up"].rank(method="first"), 3, labels=["low", "mid", "high"]); print(" ", w, g.groupby(q, observed=True).agg(n=("y", "size"), rain=("y", "mean"), mean_rate=("up_mm_h", "mean")).round(3).to_dict("index"))


def load(p):
    obs = pd.read_csv(f"{p}/obs.csv.gz"); fc = pd.read_csv(f"{p}/fc.csv.gz"); z = np.load(f"{p}/radar_cells.npz")
    for f, cs in ((obs, ["hour_end"]), (fc, ["fetched_at", "valid_time"])):
        for c in cs: f[c] = pd.to_datetime(f[c], utc=True, format="ISO8601")
    obs["ok"] = obs.ok.astype(str).str.lower().eq("true")
    return {"obs": obs, "fc": fc, "radar": {**{k: z[k] for k in ("t", "lat_e", "lon_e")}, "rate": np.maximum(z["rate"], 0)}}


def synthetic(sig, days=24, seed=0):
    """Rain blobs carried west at 8 m/s. SIGNAL 1: they survive to Nevis;
    0: Nevis rain has nothing to do with them."""
    rng = np.random.default_rng(seed); t0 = pd.Timestamp("2026-11-30", tz="UTC"); T = pd.date_range(t0, periods=days * 144, freq="10min")
    le, lo = np.round(np.arange(18.5, 15.499, -.1), 3), np.round(np.arange(-64, -57.999, .1), 3); x, y = geometry(le, lo)
    H = days * 24 + 20; a = np.zeros(H)
    for i in range(1, H): a[i] = .8 * a[i - 1] + rng.normal()
    amp = np.exp(a) * .1                                   # rain in the air column that reaches Nevis at hour i
    hrs = (T - t0).total_seconds().to_numpy() / 3600
    lag = (x * math.sin(math.radians(80)) + y * math.cos(math.radians(80))) / (8 * 3.6)
    rate = np.array([np.where(lag > -8, amp[np.clip((h + lag).astype(int), 0, H - 1)], 0) for h in hrs], "float32")
    hh = pd.date_range(t0 + pd.Timedelta(hours=1), periods=days * 24, freq="h"); i = np.arange(days * 24)
    drv = amp[i] if sig else np.exp(rng.permutation(a)[i]) * .1
    wet = rng.random(len(hh)) < np.clip(drv * .8, 0, .9)
    obs = pd.concat([pd.DataFrame({"key": k, "hour_end": hh, "value": np.where(wet & (rng.random(len(hh)) < .8), .6, 0), "ok": True}) for k in "abc"])
    fc = []
    for m in range(6):
        for f in pd.date_range(t0, periods=days * 8, freq="3h"):
            v = pd.date_range(f + pd.Timedelta(hours=1), periods=16, freq="h"); j = np.clip(((v - hh[0]) / pd.Timedelta(hours=1)).astype(int), 0, len(hh) - 1)
            fc.append(pd.DataFrame({"provider": "open-meteo", "model": f"m{m}", "fetched_at": f, "variable": "precipitation", "valid_time": v, "value": np.where(rng.random(16) < .05 + .1 * wet[j], .3, 0)}))
    return {"obs": obs, "fc": pd.concat(fc), "radar": {"t": np.array([int(z.timestamp()) for z in T]), "rate": rate, "lat_e": le, "lon_e": lo}}


if __name__ == "__main__":
    d = synthetic(float(sys.argv[2])) if sys.argv[1] == "--synthetic" else load(sys.argv[1])
    df = cases(d)
    if sys.argv[1] != "--synthetic": df.to_csv(f"{sys.argv[1]}/cases.csv", index=False)
    coverage(d["radar"]); report(df)
