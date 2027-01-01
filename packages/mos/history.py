"""The MOS model trained on past years, used until the service has earned one
on its own data.

`history.json` (built offline, 1 Jan 2027) holds LightGBM trees fitted on
about 1,000 past days: what the global models had forecast a day ahead
(Open-Meteo's Previous Runs API) against the rain one Nevis gauge measured.
It gives chances only. On held-out days it beat the usual odds and every raw
model, but it did not improve amounts, so those stay the raw median. Its
skill is for about a day ahead: on day two it was weaker, on day three gone.

It applies only inside its `bounds` (Nevis). A model the weekly job trains
here replaces it once it scores better on the newest days.
"""

from __future__ import annotations

import functools
import json
import logging
from pathlib import Path

import numpy as np

from nevis_forecast.config import Settings

from .model import MosModel

log = logging.getLogger(__name__)
PATH = Path(__file__).with_name("history.json")


@functools.lru_cache(maxsize=1)
def _read(path: Path = PATH) -> tuple[dict, MosModel]:
    import lightgbm as lgb

    d = json.loads(path.read_text(encoding="utf-8"))
    same = np.array([0.0, 1.0])                          # amounts pass through unchanged
    m = MosModel(d["version"], d["columns"], d["thresholds"], q_fc=same, q_obs=same,
                 boosters={float(t): lgb.Booster(model_str=b) for t, b in d.pop("boosters").items()},
                 notes=d["notes"], consensus=d["consensus"])
    return d, m


def load(s: Settings) -> tuple[dict, MosModel] | None:
    """(what it is and how it scored, the model), or None away from Nevis."""
    if not (s.mos.enabled and s.mos.use_history):
        return None
    try:
        d, m = _read()
    except Exception as e:
        log.warning("history MOS model unreadable: %s", e)
        return None
    lat0, lat1, lon0, lon1 = d["bounds"]
    inside = lat0 <= s.site.latitude <= lat1 and lon0 <= s.site.longitude <= lon1
    return (d, m) if inside else None
