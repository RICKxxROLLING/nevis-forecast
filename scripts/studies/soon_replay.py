"""Replay the stored rain-soon checks under different rules (1 Jan 2027).

Only SELECTs. In WSL, with NEVIS_DSN set:  python3 soon_replay.py
Each stored check keeps every layer's chance, so a rule is replayed by
combining layer chances as independent ways of seeing rain (1 - prod(1-p)),
then applying the alert's threshold, hysteresis and minimum on-time.
"""
import json
import os
import sys
from datetime import timedelta

import numpy as np
import pandas as pd

KEYS = ["rain_rate", "pws_rain_today", "pws2_rain_today", "pws3_rain_today", "pws4_rain_today"]
HIT = timedelta(minutes=20)
M = lambda n: timedelta(minutes=n)  # noqa: E731


def load():
    import psycopg
    with psycopg.connect(os.environ["NEVIS_DSN"], options="-c default_transaction_read_only=on") as c:
        s = pd.DataFrame(c.execute("SELECT issued_at, status, prob, raining_now, alert, layers FROM soon_check "
                                   "WHERE issued_at > '2026-11-30' ORDER BY 1").fetchall(),
                         columns=["t", "status", "prob", "raining", "alert", "layers"])
        o = pd.DataFrame(c.execute("SELECT s.key, s.unit, o.ts, o.value FROM observation o JOIN obs_series s "
                                   "USING (series_id) WHERE s.key = ANY(%s) AND o.ts > '2026-11-29' "
                                   "AND o.value IS NOT NULL ORDER BY 1, 3", (KEYS,)).fetchall(),
                         columns=["key", "unit", "t", "v"])
    s["t"], o["t"] = pd.to_datetime(s["t"], utc=True), pd.to_datetime(o["t"], utc=True)
    return s, o


def wet_times(o, key, min_rate=0.0):
    d = o[o["key"] == key]
    if d.empty:
        return [], None
    if key == "rain_rate":
        f = 25.4 if str(d["unit"].iloc[0]).startswith("in") else 1.0
        w = d["t"][d["v"] * f > min_rate]
    else:
        w = d["t"][d["v"].diff() > 0]
    return list(w), d["t"].iloc[0]


def onsets(times, gap=30):
    out, prev = [], None
    for t in sorted(times):
        if prev is None or t - prev > M(gap):
            out.append(t)
        prev = t
    return out


def g(ly, k, f="prob"):
    return ((ly or {}).get(k) or {}).get(f) or 0.0


def any_of(*p):
    return 1 - np.prod([1 - x for x in p])


def sat(ly):
    return g(ly, "satellite")


def tops(ly):
    v = ((ly or {}).get("satellite") or {}).get("cloud_tops_only")
    return g(ly, "satellite") if v is None else v


def n_st(ly):
    return len(((ly or {}).get("stations") or {}).get("raining") or [])


RULES = {
    "as stored": None,
    "all layers (recombined)": lambda y: any_of(g(y, "radar"), g(y, "stations"), sat(y)),
    "no model background": lambda y: any_of(g(y, "radar"), g(y, "stations"), tops(y)),
    "no satellite layer": lambda y: any_of(g(y, "radar"), g(y, "stations")),
    "radar + cloud tops": lambda y: any_of(g(y, "radar"), tops(y)),
    "radar only": lambda y: g(y, "radar"),
    "stations need radar>0 or 2 wet": lambda y: any_of(
        g(y, "radar"), tops(y), g(y, "stations") if g(y, "radar") > 0 or n_st(y) >= 2 else 0),
    "stations only": lambda y: g(y, "stations"),
}


def replay(t, p, raining, thr, hyst=0.2, min_on=15):
    on, since, starts = False, None, []
    for ti, pi, ri in zip(t, p, raining):
        if not on and (ri or pi >= thr):
            on, since = True, ti
            starts.append((ti, bool(ri)))
        elif on and not ri and pi < thr - hyst and ti - since >= M(min_on):
            on = False
    return starts


def fair(s, o, rain):
    """The rule that shipped (radar alone at 0.5 while it is current, else
    everything at 0.6) against the live one, only from the first check that
    had a radar layer, so neither gains from days without it."""
    ok = np.array([((y or {}).get("radar") or {}).get("status") == "ok" for y in s["layers"]])
    if not ok.any():
        return
    t0 = s["t"][ok].iloc[0]
    t, stored = list(s["t"]), s["prob"].fillna(0).to_numpy()
    rad = np.array([g(y, "radar") for y in s["layers"]])
    late = (s["t"] >= t0).to_numpy()
    print(f"\nfrom the first radar check {t0}: radar current in {ok[late].mean():.1%} of {late.sum()} checks")
    for key in ("rain_rate", "pws4_rain_today", "pws_rain_today"):
        w, f0 = wet_times(o, key)
        if f0 is None:
            continue
        start = max(t0, f0)
        for name, p in (("live rule", stored), ("radar decides", np.where(ok, rad + 0.1, stored))):   # 0.5 as 0.6
            print(f"{key} since {start:%d %b} | {name}: " + "alerts {} hit {} onsets {} warned {}".format(
                *score(replay(t, p, rain, 0.6), w, start, t[-1])))


def score(starts, wet, first, t_end):
    on = [x for x in onsets(wet) if x >= first]
    wetidx = pd.DatetimeIndex(wet) if wet else pd.DatetimeIndex([], tz="UTC")
    fc = [a for a, r in starts if not r and a >= first and a + HIT <= t_end]
    hit = sum(bool(((wetidx >= a - M(2)) & (wetidx <= a + HIT)).any()) for a in fc)
    warned = sum(any(M(0) < x - a <= M(30) for a, r in starts if not r) for x in on)
    return len(fc), hit, len(on), warned


def main():
    s, o = load()
    print(f"checks {len(s)}  {s['t'].iloc[0]} .. {s['t'].iloc[-1]}", flush=True)
    for k in KEYS:
        w, f = wet_times(o, k)
        print(f"{k}: first {f}, wet readings {len(w)}, rain starts {len(onsets(w))}")
    t, rain = list(s["t"]), list(s["raining"].fillna(False))
    tem, tem0 = wet_times(o, "rain_rate")
    tem5, _ = wet_times(o, "rain_rate", 0.5)
    cot, cot0 = wet_times(o, "pws4_rain_today")
    truth = {"Tempest any rain": (tem, tem0), "Tempest >=0.5 mm/h": (tem5, tem0), "cottage": (cot, cot0),
             "Tempest or cottage": (sorted(tem + cot), tem0)}
    print("\nrule | thr | " + " | ".join(f"{k}: alerts hit onsets warned" for k in truth))
    for name, f in RULES.items():
        p = s["prob"].fillna(0).to_numpy() if f is None else np.array([f(y) for y in s["layers"]])
        for thr in (0.6,) if f is None else (0.3, 0.4, 0.5, 0.6, 0.7):
            st = replay(t, p, rain, thr)
            cells = ["{} {} {} {}".format(*score(st, w, f0, t[-1])) if f0 is not None else "-" for w, f0 in truth.values()]
            print(f"{name} | {thr} | " + " | ".join(cells))
    fair(s, o, rain)
    if "--fair" in sys.argv:
        return
    print("\nbrier of P(rain within 10 min) at the Tempest, dry-now checks:")
    sel = (s["t"] >= tem0) & ~s["raining"].fillna(False) if tem0 is not None else s["t"].isna()
    w = pd.DatetimeIndex(tem)
    y = np.array([((w > a) & (w <= a + M(10))).any() for a in s["t"][sel]], float)
    for name, f in RULES.items():
        p = s["prob"].fillna(0)[sel].to_numpy() if f is None else np.array([f(v) for v in s["layers"][sel]])
        print(f"  {name}: {np.mean((p - y) ** 2):.5f}  (always {y.mean():.4f}: {np.mean((y.mean() - y) ** 2):.5f})")
    for lay, f in {"radar": lambda v: g(v, "radar"), "stations": lambda v: g(v, "stations"), "satellite": sat,
                   "cloud tops": tops}.items():
        p = np.array([f(v) for v in s["layers"][sel]])
        r = [f"{a:.1f}-{b:.1f}: n={int(q.sum())} rained={y[q].mean():.2f}" for a, b in
             ((0.05, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)) if (q := (p >= a) & (p < b)).any()]
        print(f"  reliability {lay}: " + "; ".join(r))
    print("\nevery forecast alert since the Tempest (UTC): layers, minutes to next rain at Tempest / cottage")
    al = s["alert"].fillna(False).astype(bool)
    for _, r in s[al & ~al.shift(fill_value=False) & ~s["raining"].fillna(False)].iterrows():
        if tem0 is None or r["t"] < tem0:
            continue
        nx = [next((round((x - r["t"]).total_seconds() / 60) for x in ww if x >= r["t"] - M(5)), None) for ww in (tem, cot)]
        y_ = r["layers"] or {}
        print(f"{r['t']:%m-%d %H:%M} p={r['prob']:.2f} radar={g(y_, 'radar'):.2f} st={g(y_, 'stations'):.2f}"
              f"{((y_.get('stations') or {}).get('raining'))} sat={sat(y_):.2f} tops={tops(y_):.2f} next={nx}")
    print("\neach Tempest rain start: layer chances at the checks 20, 10 and 2 min before")
    for x in onsets(tem):
        row = []
        for m in (20, 10, 2):
            q = s[(s["t"] <= x - M(m)) & (s["t"] > x - M(m + 5))]
            if len(q):
                y_ = q["layers"].iloc[-1]
                row.append(f"-{m}: r={g(y_, 'radar'):.2f} s={g(y_, 'stations'):.2f} sat={sat(y_):.2f}")
        peak = max((v for a, v in zip(o[o.key == 'rain_rate'].t, o[o.key == 'rain_rate'].v) if x <= a <= x + M(15)), default=0)
        print(f"{x:%m-%d %H:%M} peak={peak:.3f} | " + " | ".join(row))


if __name__ == "__main__":
    sys.exit(main())
