"""The `verify` command: score baselines (and later, our own forecasts) and
write the report as Markdown and HTML.

A report that only shows our own scores is a marketing document. Every row
here is shown beside persistence and climatology scored on the same cases.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from nevis_forecast.config import Settings, Window
from nevis_forecast.db import Database

from .baselines import climatology_prob, model_window_forecast, nowcast_window_forecast, persistence, window_totals
from .scores import Scores, brier_skill, score

RAIN_KEY = "rain_today"
# Our own models on trial: scored beside the others once they have runs,
# never in the forecast median or the correction.
TRIAL_MODELS = ["wrf_1km"]


def with_trial_models(db, model_fc: dict[str, pd.DataFrame], variable: str, start: datetime,
                      end: datetime) -> dict[str, pd.DataFrame]:
    """Add each trial model that has runs in the period (none at Beach)."""
    out = dict(model_fc)
    for m in TRIAL_MODELS:
        fc = db.load_forecast_values(m, variable, start, end)
        if not fc.empty:
            out[m] = fc
    return out


PEAK_MODEL = "wrf_1km"


def load_peak_fields(db, start: datetime, end: datetime) -> list:
    """PEAK's hourly rain maps for runs issued in [start - 4 days, end), the
    same span `load_forecast_values` reads."""
    from . import spatial

    try:
        rows = db.wrf_fields_since(start - timedelta(days=5))
    except Exception:                    # no map table (Beach, old database)
        return []
    lo = pd.Timestamp(start) - pd.Timedelta(days=4)
    return [spatial.field_from_row("nevis", r) for r in rows
            if r["model"] == PEAK_MODEL and lo <= pd.Timestamp(r["issued_at"]) < pd.Timestamp(end)]


def peak_at_point(fields: list, lat: float, lon: float) -> pd.DataFrame:
    """PEAK's rain at a point from its maps, shaped like `load_forecast_values`
    (one run per map, issued when the house forecast was), so a station is
    scored on PEAK's rain over that station, not over the house."""
    from . import spatial

    parts = []
    for f in fields:
        v = spatial.point_rain(f, lat, lon)
        if v is None:
            continue
        parts.append(pd.DataFrame({"fetched_at": pd.Timestamp(f.issued_at),
                                   "valid_time": pd.to_datetime(list(f.valid_end), utc=True),
                                   "value": v.round(3)}))
    if not parts:
        return pd.DataFrame(columns=["fetched_at", "valid_time", "value"])
    df = pd.concat(parts, ignore_index=True)
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True)
    return df.sort_values(["fetched_at", "valid_time"], ignore_index=True)


def at_station(model_fc: dict[str, pd.DataFrame], peak_fields: list, lat: float, lon: float) -> dict[str, pd.DataFrame]:
    """The forecasts to score at a station. The global models are the house
    point (their grid cells span all three gauges); PEAK's 1 km grid does
    not, so it is read from its map at the station. With no maps PEAK is
    left out there rather than scored on the house point."""
    if PEAK_MODEL not in model_fc:
        return model_fc
    out = {k: v for k, v in model_fc.items() if k != PEAK_MODEL}
    fc = peak_at_point(peak_fields, lat, lon)
    if not fc.empty:
        out[PEAK_MODEL] = fc
    return out


@dataclass
class Row:
    forecast: str
    kind: str
    s: Scores
    persistence_csi: float | None
    climatology_brier: float | None


RADAR_VARIANT = "radar"
RADAR_ROW = "nowcast, radar only (Météo-France)"
HYBRID_VARIANT = "hybrid"
HYBRID_ROW = "nowcast, hybrid (radar + layers)"
SAME_CASES = " · same cases"


def score_window(hourly: pd.DataFrame, model_fc: dict[str, pd.DataFrame], w: Window, settings: Settings,
                 nowcast: pd.DataFrame | None = None, radar_nowcast: pd.DataFrame | None = None,
                 hybrid_nowcast: pd.DataFrame | None = None, same_cases: bool = False) -> list[Row]:
    v = settings.verification
    thr = v.rain_threshold_mm
    targets = window_totals(hourly, w.start_h, w.length_h)
    pers = persistence(hourly, w.length_h).reindex(targets.index)
    clim = climatology_prob(targets, w.start_h, w.length_h, thr, settings.site.timezone, v.climatology_prior_strength)

    base_ok = targets["complete"] & pers.notna() & clim.notna()
    forecasts: dict[str, tuple[str, pd.Series | None, pd.Series | None]] = {
        "persistence": ("baseline", pers, None),
        "climatology": ("baseline", None, clim),
    }
    for model, fc in model_fc.items():
        if model in TRIAL_MODELS:
            prefix, kind = "wrf-home", "trial model"
        else:
            prefix = "meteo-france" if settings.arome is not None and model == settings.arome.model else "open-meteo"
            kind = "raw model"
        forecasts[f"{prefix} {model}"] = (kind, model_window_forecast(fc, targets.index, w.start_h, w.length_h), None)
    # The nowcast reaches 3.5 h, so it is scored on the 0–3 h windows only.
    if nowcast is not None and w.start_h + w.length_h <= 3:
        amt, pr = nowcast_window_forecast(nowcast, targets.index, w.start_h, w.length_h, thr)
        forecasts["nowcast"] = ("nowcast", amt, pr)
        # The satellite part alone, from runs that also had the warm-shower
        # layers: if the full nowcast does not beat this, the layers are not
        # helping. (Older runs were satellite only; they count for both.)
        if "sat_member_mm" in nowcast.columns and nowcast["sat_member_mm"].notna().any():
            sat = nowcast.assign(member_mm=nowcast["sat_member_mm"].where(nowcast["sat_member_mm"].notna(),
                                                                          nowcast["member_mm"]))
            amt2, pr2 = nowcast_window_forecast(sat, targets.index, w.start_h, w.length_h, thr)
            forecasts["nowcast, satellite only"] = ("nowcast part", amt2, pr2)
    # The same ensemble on Météo-France radar alone: a candidate, not published.
    if radar_nowcast is not None and not radar_nowcast.empty and w.start_h + w.length_h <= 3:
        amt3, pr3 = nowcast_window_forecast(radar_nowcast, targets.index, w.start_h, w.length_h, thr)
        forecasts[RADAR_ROW] = ("nowcast variant", amt3, pr3)
    if hybrid_nowcast is not None and not hybrid_nowcast.empty and w.start_h + w.length_h <= 3:
        amt4, pr4 = nowcast_window_forecast(hybrid_nowcast, targets.index, w.start_h, w.length_h, thr)
        forecasts[HYBRID_ROW] = ("nowcast variant", amt4, pr4)

    def ok_for(amount, prob):
        ok = base_ok.copy()
        if amount is not None:
            ok &= amount.notna()
        if prob is not None:
            ok &= prob.notna()
        return ok

    def row(name, kind, amount, prob, ok):
        obs = targets.loc[ok, "observed"]
        s = score(obs, amount[ok] if amount is not None else None, prob[ok] if prob is not None else None, thr)
        p = score(obs, pers[ok], None, thr)
        c = score(obs, None, clim[ok], thr)
        return Row(name, kind, s, p.csi, c.brier)

    rows = [row(name, kind, amount, prob, ok_for(amount, prob))
            for name, (kind, amount, prob) in forecasts.items()]
    # The radar variants start later than the satellite nowcast, so their
    # rows above are on fewer, different cases. Score every nowcast again on
    # the cases all of them have, so they can be compared directly.
    nc = {n: f for n, f in forecasts.items() if f[0] in ("nowcast", "nowcast variant")}
    if same_cases and "nowcast" in nc and len(nc) > 1:
        common = base_ok.copy()
        for kind, amount, prob in nc.values():
            common &= ok_for(amount, prob)
        for name, (kind, amount, prob) in nc.items():
            rows.append(row(f"{name}{SAME_CASES}", "same cases", amount, prob, common))
    return rows


def _f(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def render_markdown(results: dict[str, list[Row]], settings: Settings, start: datetime, end: datetime,
                    notes: list[str]) -> str:
    v = settings.verification
    out = [
        f"# Verification — {settings.site.name}",
        "",
        f"Period {start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} UTC · "
        f"event = rain > {v.rain_threshold_mm} mm in the window · generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC",
        "",
        "Each row is scored only on cases where that forecast, persistence and "
        "climatology all exist, and the persistence CSI and climatology Brier "
        "beside it are on those same cases. BSS > 0 beats climatology; CSI above "
        "the persistence column beats persistence.",
        "",
    ]
    for n in notes:
        out.append(f"> {n}")
    if notes:
        out.append("")
    for wname, rows in results.items():
        out += [
            f"## {wname}",
            "",
            "| forecast | type | n | base rate | CSI | CSI persistence | POD | FAR | bias | Brier | BSS vs clim | MAE mm |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            s = r.s
            out.append(
                f"| {r.forecast} | {r.kind} | {s.n} | {_f(s.base_rate, True)} | {_f(s.csi)} | {_f(r.persistence_csi)} | "
                f"{_f(s.pod)} | {_f(s.far)} | {_f(s.bias)} | {_f(s.brier)} | "
                f"{_f(brier_skill(s.brier, r.climatology_brier))} | {_f(s.mae_mm)} |"
            )
        out.append("")
    return "\n".join(out)


def markdown_to_html(md: str, title: str) -> str:
    """Just enough Markdown for these reports: headings, tables, quotes,
    paragraphs, bold."""
    body, table = [], []

    def inline(t: str) -> str:
        return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(t))

    def flush_table():
        if not table:
            return
        rows = [r for r in table if not re.fullmatch(r"\|[-| ]+\|", r)]
        cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
        body.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells[0]) + "</tr></thead><tbody>")
        for r in cells[1:]:
            body.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
        body.append("</tbody></table>")
        table.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush_table()
        if line.startswith("## "):
            body.append(f"<h2>{inline(line[3:])}</h2>")
        elif line.startswith("# "):
            body.append(f"<h1>{inline(line[2:])}</h1>")
        elif line.startswith("> "):
            body.append(f"<blockquote>{inline(line[2:])}</blockquote>")
        elif line.startswith("- "):
            body.append(f"<li>{inline(line[2:])}</li>")
        elif line.strip():
            body.append(f"<p>{inline(line)}</p>")
    flush_table()
    css = ("body{font:14px/1.5 system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 16px}"
           "table{border-collapse:collapse;margin:1em 0}td,th{border:1px solid #ccc;padding:4px 8px;text-align:right}"
           "td:first-child,th:first-child,td:nth-child(2){text-align:left}blockquote{color:#8a4b00}")
    return (f"<!doctype html><meta charset=utf-8><title>{html.escape(title)}</title>"
            f"<style>{css}</style>" + "\n".join(body))


def load_nowcast(settings: Settings, db, start: datetime, end: datetime, notes: list[str] | None = None,
                 point: str | None = None):
    """Nowcast runs at the point where the rain is measured."""
    if settings.goes is None or not settings.goes.enabled:
        return None
    point = point or settings.scoring_point()
    runs = db.nowcast_points(point, start, end)
    if notes is not None:
        if runs.empty:
            notes.append("No nowcast runs in this period.")
        else:
            where = point if point != "house" else "the house"
            if settings.goes.source == "mrms":
                notes.append(f"Nowcast scored at {where}. It moves NOAA's MRMS radar rain rate forward: "
                             "measured rain, with no satellite proxy and no warm-shower layers.")
            else:
                notes.append(f"Nowcast scored at {where}. Its satellite part is a GOES IR cloud-top **proxy**, not a "
                             "measurement, and cannot see warm trade-wind showers; since 2026-11-12 the model "
                             "background (scaled by low cloud upwind) and the station nearcast add those. "
                             "\"Satellite only\" scores the cold-top part alone, to show whether the additions help.")
    return runs


def load_radar_nowcast(settings: Settings, db, start: datetime, end: datetime, point: str | None = None,
                       variant: str = RADAR_VARIANT):
    """A Météo-France radar nowcast variant's runs at the scoring point
    (stored as "<point>|radar" or "<point>|hybrid"), or None where it isn't run."""
    if not settings.mf_radar.enabled or not settings.mf_radar.nowcast:
        return None
    runs = db.nowcast_points(f"{point or settings.scoring_point()}|{variant}", start, end)
    return None if runs.empty else runs


def onekm_section(settings: Settings) -> str:
    """Our 1 km maps against the Météo-France radar (the /1km page), from
    the hourly job's summary: day 1, rain over 0.5 mm in the hour."""
    from . import onekm

    sm = onekm.load_summary(settings)
    if not sm or not sm.get("areas"):
        return ""
    scales = sm["scales_km"]
    out = ["", "## 1 km maps against the radar (verification only)", "",
           f"Day 1 (6–30 h), rain over 0.5 mm in the hour, last {sm['days']} days; skill = fractions skill score "
           "for each window size, \"useful\" = 0.5 + half the rainy fraction. Details at /1km.", "",
           "| area | model | hours | rainy hours | " + " | ".join(f"skill {k} km" for k in scales)
           + " | useful mark | rain area ÷ seen |",
           "|" + "---|" * (6 + len(scales))]
    for a in sm["areas"].values():
        for m in a["models"].values():
            d = m["leads"].get("day 1 (6–30 h)")
            if not d or not d.get("hours"):
                continue
            f = d["fss"]["0.5"]
            cells = [_f(f["by_scale"].get(str(k))) for k in scales]
            out.append(f"| {a['label']} | {m['label']} | {d['hours']} | {d['wet_hours']} | " + " | ".join(cells)
                       + f" | {_f(f['useful'])} | {_f(f['area_bias'])} |")
    return chr(10).join(out) + chr(10) if len(out) > 6 else ""


def run(settings: Settings, db: Database, start: datetime, end: datetime, out_dir: str | None = None) -> tuple[str, Path | None]:
    rain_key = settings.pairing.get("precipitation", RAIN_KEY)
    hourly = db.load_obs_hourly(rain_key, start, end)
    notes = [f"Observed rain from `{rain_key}`"
             + (" — a nearby weather station, not the house gauge." if settings.scoring_point() != "house" else ".")]
    if hourly.empty:
        notes.append(f"No hourly observations for `{rain_key}` in this period — nothing can be scored. "
                     "Check that the sensor is reporting and that `nevis rollup` has run.")
        md = render_markdown({}, settings, start, end, notes)
    else:
        if (~hourly["complete"]).mean() > 0.01:
            notes.append(f"{(~hourly['complete']).mean():.1%} of hours are incompletely observed and excluded.")
        model_fc = {m: db.load_forecast_values(m, "precipitation", start, end) for m in settings.forecast_models()}
        for m, fc in model_fc.items():
            if fc.empty:
                notes.append(f"No logged forecasts for {m} in this period.")
        model_fc = with_trial_models(db, model_fc, "precipitation", start, end)
        if "wrf_1km" in model_fc:
            notes.append("`wrf-home wrf_1km` is PEAK, our own 1 km model (trial; Precipitation Estimates At 1 Km): one run a night from 00 UTC GFS, "
                         "issued when it finishes (~11:00 UTC, measured 24–30 Nov), so every case uses a run at least ~11 h old. "
                         "It has far fewer cases than the other models; read its row as provisional.")
        nowcast = load_nowcast(settings, db, start, end, notes)
        radar = load_radar_nowcast(settings, db, start, end)
        hybrid = load_radar_nowcast(settings, db, start, end, variant=HYBRID_VARIANT)
        pub = settings.nowcast.publish
        if hybrid is not None:
            notes.append(f"\"{HYBRID_ROW}\" (from 2026-11-30) is the radar nowcast with the warm-shower layers "
                         "(model background, station nearcast, terrain) added on top: measured rain in place of the "
                         "satellite proxy. It draws the page's map"
                         + ("; it is also what Home Assistant gets." if pub == "hybrid" else "."))
        if radar is not None:
            notes.append(f"\"{RADAR_ROW}\" (from 2026-11-30): the same ensemble run on Météo-France's "
                         "Antilles radar mosaic (Le Moule and Diamant, 500 m) alone, without the satellite or the "
                         "warm-shower layers. Nevis is 161 km from Le Moule (quality ~62 of 100)."
                         + (" Home Assistant gets it since 2026-12-07 (before that, the satellite nowcast)."
                            if pub == "radar" else ""))
        if pub == "satellite":
            notes.append("Home Assistant gets the satellite nowcast (`nowcast.publish: satellite`).")
        if radar is not None or hybrid is not None:
            notes.append(f"Rows ending \"{SAME_CASES.strip(' ·')}\" score every nowcast again on only the cases all of "
                         "them have, so they compare directly; the rows above them use each one's own cases.")
        # PEAK is scored on its rain over each gauge (from its 1 km map), not
        # over the house: 1–6 km is several of its grid squares. The global
        # models keep the house point; their cells span all three gauges.
        peak_fields = load_peak_fields(db, start, end) if PEAK_MODEL in model_fc else []
        scored = next((st for st in settings.stations if st.rain_key == rain_key), None)
        main_fc = model_fc
        if scored is not None and PEAK_MODEL in model_fc:
            main_fc = at_station(model_fc, peak_fields, scored.latitude, scored.longitude)
            notes.append(f"`wrf-home {PEAK_MODEL}` is scored on PEAK's rain over each gauge, read from its 0.01° rain map "
                         f"({len(peak_fields)} maps in the period), not on its house point; the other models use the house point.")
        results = {w.name: score_window(hourly, main_fc, w, settings, nowcast, radar, hybrid, same_cases=True)
                   for w in settings.verification.windows}
        # Every other station with a rain gauge in HA gets its own tables:
        # how much the island's rain differs over a few km is itself evidence.
        for st in settings.stations:
            if not st.rain_key or st.rain_key == rain_key:
                continue
            h2 = db.load_obs_hourly(st.rain_key, start, end)
            if h2.empty:
                notes.append(f"No hourly observations yet from {st.name} (`{st.rain_key}`).")
                continue
            nc2 = load_nowcast(settings, db, start, end, None, st.name)
            rd2 = load_radar_nowcast(settings, db, start, end, st.name)
            hy2 = load_radar_nowcast(settings, db, start, end, st.name, HYBRID_VARIANT)
            st_fc = at_station(model_fc, peak_fields, st.latitude, st.longitude)
            for w in settings.verification.windows:
                results[f"{w.name} · at {st.name}"] = score_window(h2, st_fc, w, settings, nc2, rd2, hy2, same_cases=True)
        md = render_markdown(results, settings, start, end, notes)
        md += onekm_section(settings)
    path = None
    out_dir = out_dir or settings.verification.reports_dir
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        stem = f"verify_{end:%Y%m%d_%H%M}"
        (d / f"{stem}.md").write_text(md, encoding="utf-8")
        path = d / f"{stem}.html"
        path.write_text(markdown_to_html(md, f"Verification {end:%Y-%m-%d}"), encoding="utf-8")
    return md, path
