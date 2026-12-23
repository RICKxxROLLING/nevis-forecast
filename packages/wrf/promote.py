"""The nightly run takes the best physics experiment found so far.

The daytime screen (config/wrf_experiments.yaml) re-runs past nights with
one change each, and the Nevis service scores them beside the nightly run's
own maps for the same hours (verify/screen.py, published in /api/onekm).
Before each nightly run this picks the experiment to adopt, if any:

  - scored on every screen night (Guadeloupe 1 km, the same hours as the
    nightly's own maps);
  - skill: the mean of the fractions skill at 11 and 21 km (> 0.5 mm, against
    the Le Moule radar) beats the nightly's by at least `min_gain`;
  - its rain over the radar lands in [rain_ratio_min, rain_ratio_max]
    (no trading a dry bias for a wet one);
  - at the Nevis gauges it keeps at least `min_gauge_share` of the nightly's
    rain (the forecast is for Nevis; Guadeloupe is where the radar is good);
  - a side test with the same physics on other nights (its own `cycles:`),
    once scored, also keeps its rain over the radar in that range (H rained
    1.3x the radar on the screen's two nights but 2.9x on wet 4-6 Dec);
  - it costs at most `max_cost_factor` times the screen's expected hours,
    needs no other parent model, and has not failed a nightly run;

and of those, the one with the highest skill. None qualifying: the nightly
keeps config/wrf.yaml as it is.

The choice is saved in work_dir/promotion.json, every change is logged in
work_dir/promotions.log, and each run's map carries the name ("physics").
If the scores can't be fetched, the saved choice stands. A nightly run that
fails with an adopted experiment puts it on the failed list, so it is never
picked again until that list is cleared.

`promote: pin:` in config/wrf.yaml overrides all of this: the nightly always
runs that experiment and the scores are not read. A pinned run that fails is
logged but not put on the failed list, so the next night tries it again.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import httpx

from . import experiments as wx
from .config import Promote, WrfConfig

log = logging.getLogger(__name__)

STATE = "promotion.json"
HISTORY = "promotions.log"


def skill(row: dict) -> float | None:
    g = row.get("wrf_1km_gp") or {}
    if g.get("fss_11") is None or g.get("fss_21") is None:
        return None
    return (g["fss_11"] + g["fss_21"]) / 2


def choose(screen: dict | None, spec: dict, rule: Promote, failed: set[str] = frozenset()) -> dict:
    """{"name": the experiment to adopt or None, "skill", "control_skill",
    "why": {experiment: reason it was not picked, or "best"}}."""
    rows = {r["name"]: r for r in (screen or {}).get("rows", [])}
    control = rows.get("control")
    out: dict = {"name": None, "skill": None, "control_skill": None, "why": {}}
    if not control or skill(control) is None:
        out["why"]["control"] = "no control scores yet"
        return out
    base = skill(control)
    out["control_skill"] = round(base, 3)
    nights = {f"{c[:4]}-{c[4:6]}-{c[6:8]}" for c in spec.get("cycles", [])}
    hours = (control.get("wrf_1km_gp") or {}).get("hours")
    gauge0 = (control.get("nevis_gauges") or {}).get("model_mm")
    expected = float(spec.get("expected_hours", 4.5))
    best = None
    for name, e in spec.get("experiments", {}).items():
        r = rows.get(name)
        g = (r or {}).get("wrf_1km_gp") or {}
        s = skill(r) if r else None
        if name in failed:
            why = "failed a nightly run"
        elif e.get("cycles"):
            why = "a side test on other nights, not the screen's"
        elif e.get("parent"):
            why = "needs another parent model every night"
        elif float(e.get("hours") or expected) > rule.max_cost_factor * expected:
            why = f"costs {float(e['hours']):g} h a run against {expected:g} h"
        elif not r or s is None or not nights <= set(r.get("cycles", [])) or g.get("hours") != hours:
            why = "not scored on every screen night yet"
        elif s < base + rule.min_gain:
            why = f"skill {s:.3f} not {rule.min_gain:g} above the nightly's {base:.3f}"
        elif not (g.get("rain_ratio") is not None and rule.rain_ratio_min <= g["rain_ratio"] <= rule.rain_ratio_max):
            why = f"rain {g.get('rain_ratio')} of the radar, outside {rule.rain_ratio_min:g}–{rule.rain_ratio_max:g}"
        elif gauge0 and ((r.get("nevis_gauges") or {}).get("model_mm") or 0) < rule.min_gauge_share * gauge0:
            why = f"under {rule.min_gauge_share:.0%} of the nightly's rain at the Nevis gauges"
        elif side := _side_nights_fail(e, spec, rows, rule):
            why = side
        else:
            why = None
            if best is None or s > best[1]:
                best = (name, s)
        out["why"][name] = why or f"qualifies, skill {s:.3f}"
    if best:
        out["name"], out["skill"] = best[0], round(best[1], 3)
        out["why"][best[0]] = f"best, skill {best[1]:.3f} against the nightly's {base:.3f}"
    return out


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def decide(cfg: WrfConfig, spec: dict | None = None, get=None, now: datetime | None = None) -> dict:
    """Choose, save and log. Returns the saved state ({"name": … or None})."""
    work = Path(cfg.work_dir).expanduser()
    path = work / STATE
    old = _read(path)
    failed = set(old.get("failed", []))
    spec = spec if spec is not None else wx.load()
    now = now or datetime.now(UTC)
    if cfg.promote.pin:
        if cfg.promote.pin not in spec.get("experiments", {}):
            raise ValueError(f"promote.pin {cfg.promote.pin}: no such experiment")
        pick = {"name": cfg.promote.pin, "skill": None, "control_skill": None,
                "why": {cfg.promote.pin: "pinned in config/wrf.yaml"}, "from": "pin"}
        return _save(work, old, pick, failed, now)
    try:
        resp = (get or httpx.get)(cfg.promote.screen_url, timeout=30)
        resp.raise_for_status()
        pick = choose(resp.json().get("screen"), spec, cfg.promote, failed)
        pick["from"] = "screen"
    except Exception as e:                       # the site is down: keep the last choice
        log.warning("promotion: screen scores unavailable (%s); keeping %s", e, old.get("name"))
        keep = old.get("name") if old.get("name") in spec.get("experiments", {}) and old.get("name") not in failed else None
        pick = {**{k: old.get(k) for k in ("skill", "control_skill", "why")}, "name": keep,
                "from": f"saved ({type(e).__name__})"}
    return _save(work, old, pick, failed, now)


def _save(work: Path, old: dict, pick: dict, failed: set[str], now: datetime) -> dict:
    """Write the choice to STATE, and a line to HISTORY if it changed."""
    state = {**pick, "failed": sorted(failed), "decided_at": now.isoformat()}
    if pick["name"] != old.get("name"):
        line = (f"{now:%Y-%m-%d %H:%M} UTC  {old.get('name') or 'config/wrf.yaml'} -> "
                f"{pick['name'] or 'config/wrf.yaml'}  ({pick.get('why', {}).get(pick['name'], pick['from']) if pick['name'] else pick['from']})")
        log.warning("promotion: %s", line)
        work.mkdir(parents=True, exist_ok=True)
        with (work / HISTORY).open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        state["changed_at"] = now.isoformat()
    else:
        state["changed_at"] = old.get("changed_at")
    work.mkdir(parents=True, exist_ok=True)
    (work / STATE).write_text(json.dumps(state, indent=1), encoding="utf-8")
    return state


def mark_failed(cfg: WrfConfig, name: str) -> None:
    """Log an adopted experiment's failed night. Unless it is pinned, it is
    never adopted again."""
    path = Path(cfg.work_dir).expanduser() / STATE
    st = _read(path)
    if name != cfg.promote.pin:
        st["failed"] = sorted(set(st.get("failed", [])) | {name})
    st["name"] = None
    path.write_text(json.dumps(st, indent=1), encoding="utf-8")
    with (path.parent / HISTORY).open("a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC  {name} failed a nightly run; back to config/wrf.yaml\n")


def nightly_config(cfg: WrfConfig, spec: dict | None = None, get=None) -> tuple[WrfConfig, str | None]:
    """The config tonight's run uses, and the adopted experiment's name."""
    if not cfg.promote.enabled:
        return cfg, None
    spec = spec if spec is not None else wx.load()
    st = decide(cfg, spec, get)
    name = st.get("name")
    if not name:
        return cfg, None
    how = "" if st["from"] == "pin" else "promoted from the screen: "
    print(f"physics: {name} ({how}{st['why'].get(name, '')})")
    return wx.adopt(cfg, spec, name), name


_NOT_PHYSICS = {"about", "cycles", "hours", "needs"}


def _physics(e: dict) -> dict:
    return {k: v for k, v in (e or {}).items() if k not in _NOT_PHYSICS}


def _side_nights_fail(e: dict, spec: dict, rows: dict, rule: Promote) -> str | None:
    """The reason a side test of the same physics rules this one out, or None."""
    mine = _physics(e)
    for name, other in spec.get("experiments", {}).items():
        if not other.get("cycles") or _physics(other) != mine:
            continue
        ratio = ((rows.get(name) or {}).get("wrf_1km_gp") or {}).get("rain_ratio")
        if ratio is not None and not rule.rain_ratio_min <= ratio <= rule.rain_ratio_max:
            return (f"rain {ratio} of the radar on {name}'s nights, outside "
                    f"{rule.rain_ratio_min:g}–{rule.rain_ratio_max:g}")
    return None
