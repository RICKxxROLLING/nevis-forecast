"""Score the global models' day-ahead rain over years at one Nevis gauge, and
write packages/verify/longterm.json, the long-term side of the Lab's ranking
(1 Jan 2027). Only summary scores are written: the daily gauge values belong
to others and stay out of the repo.

    python3 longterm_rank.py DAILY.pkl > packages/verify/longterm.json

DAILY.pkl: one row per local day, mm; TH is the Paradise gauge, the rest are
Open-Meteo Previous Runs forecasts made about a day before (previous_day1).
Only days with the gauge and all five models count, so every model is scored
on the same days.
"""
import json
import sys

import numpy as np
import pandas as pd

MODELS = {"ec": "ecmwf_ifs025", "gf": "gfs_seamless", "ic": "icon_seamless",
          "uk": "ukmo_seamless", "me": "meteofrance_seamless"}
BLOCK, DRAWS = 7, 4000      # week-long blocks: neighbouring days are alike

d = pd.read_pickle(sys.argv[1]).dropna(subset=[*MODELS, "TH"]).rename(columns=MODELS)
names = list(MODELS.values())
err = d[names].sub(d["TH"], axis=0).abs()
best = err.mean().idxmin()

rng = np.random.default_rng(0)
days = (rng.integers(0, len(d) - BLOCK + 1, (DRAWS, len(d) // BLOCK + 1))[:, :, None] + np.arange(BLOCK))
days = days.reshape(DRAWS, -1)[:, :len(d)]
behind = err.sub(err[best], axis=0).to_numpy()[days].mean(axis=1)     # draws × models
low = np.percentile(behind, 2.5, axis=0)

print(json.dumps({
    "station": "Paradise", "start": str(d.index[0].date()), "end": str(d.index[-1].date()), "n": len(d),
    "bounds": [17.0, 17.3, -62.7, -62.5],
    "models": [{
        "model": m, "n": len(d), "mae_mm": round(float(err[m].mean()), 3),
        "bias_ratio": round(float(d[m].sum() / d["TH"].sum()), 2),
        # not clearly behind the best: 95% interval of the gap reaches zero
        "level_with_best": bool(m == best or low[i] <= 0),
    } for i, m in sorted(enumerate(names), key=lambda x: err[x[1]].mean())],
}, indent=1))
