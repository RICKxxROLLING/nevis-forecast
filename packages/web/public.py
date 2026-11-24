"""What a visitor from the internet may see.

The page is diagnostic, and some of what it shows is fine on the LAN but not
on a public hostname:

  * the exact house position (plan §10: only in .env) — rounded to 0.01°,
    about 1 km;
  * raw error text, which can carry internal addresses and hostnames
    ("cannot reach http://10.3.1.134:8123") — replaced by plain statuses;
  * Home Assistant entity IDs and per-job details — dropped.

Station positions are public on wunderground.com and are left as they are.
Everything here works on copies; the LAN view is never changed.
"""

from __future__ import annotations

import copy

HOUSE_ROUND_DEG = 2   # decimals: 0.01° ≈ 1.1 km

STATUS_TEXT = {
    "ok": None,
    "dry": "no cloud top cold enough for the satellite proxy",
    "stale": "satellite data is late",
    "insufficient": "not enough recent satellite frames",
}


def _house(points: dict) -> dict:
    h = points.get("house")
    if h:
        h["lat"] = round(h["lat"], HOUSE_ROUND_DEG)
        h["lon"] = round(h["lon"], HOUSE_ROUND_DEG)
        h["approximate"] = True
    return points


def health(h: dict) -> dict:
    out = copy.deepcopy(h)
    for c in out.get("checks", {}).values():
        for k in ("detail", "last_error", "models_logged", "models_configured"):
            c.pop(k, None)
    return out


def summary(s: dict) -> dict:
    out = copy.deepcopy(s)
    out["rain_source"]["entity_id"] = None
    out["jobs"] = {k: {"ok": v.get("ok"), "at": v.get("at")} for k, v in out.get("jobs", {}).items()}
    out["health"] = health(out["health"])
    return out


def nowcast(n: dict) -> dict:
    out = copy.deepcopy(n)
    _house(out.get("points", {}))
    if out.get("latest"):
        out["latest"]["detail"] = STATUS_TEXT.get(out["latest"].get("status"))
        lay = out["latest"].get("layers")
        if lay:
            lay.pop("error", None)
            for k in ("background", "nearcast"):
                if isinstance(lay.get(k), dict):
                    lay[k].pop("detail", None)
    return out


def radar(r: dict) -> dict:
    out = copy.deepcopy(r)
    _house(out.get("points", {}))
    return out


def satellite(sat: dict) -> dict:
    out = copy.deepcopy(sat)
    _house(out.get("points", {}))
    return out


def wrf(w: dict) -> dict:
    out = copy.deepcopy(w)
    _house(out.get("points", {}))
    return out
