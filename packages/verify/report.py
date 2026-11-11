"""The `verify` command: score baselines (and later, our own forecasts) and
write the report as Markdown and HTML.

A report that only shows our own scores is a marketing document. Every row
here is shown beside persistence and climatology scored on the same cases.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from nevis_forecast.config import Settings, Window
from nevis_forecast.db import Database

from .baselines import climatology_prob, model_window_forecast, persistence, window_totals
from .scores import Scores, brier_skill, score

RAIN_KEY = "rain_today"


@dataclass
class Row:
    forecast: str
    kind: str
    s: Scores
    persistence_csi: float | None
    climatology_brier: float | None


def score_window(hourly: pd.DataFrame, model_fc: dict[str, pd.DataFrame], w: Window, settings: Settings) -> list[Row]:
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
        forecasts[f"open-meteo {model}"] = ("raw model", model_window_forecast(fc, targets.index, w.start_h, w.length_h), None)

    rows = []
    for name, (kind, amount, prob) in forecasts.items():
        ok = base_ok.copy()
        if amount is not None:
            ok &= amount.notna()
        if prob is not None:
            ok &= prob.notna()
        obs = targets.loc[ok, "observed"]
        s = score(obs, amount[ok] if amount is not None else None, prob[ok] if prob is not None else None, thr)
        p = score(obs, pers[ok], None, thr)
        c = score(obs, None, clim[ok], thr)
        rows.append(Row(name, kind, s, p.csi, c.brier))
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


def run(settings: Settings, db: Database, start: datetime, end: datetime, out_dir: str | None = None) -> tuple[str, Path | None]:
    rain_key = settings.pairing.get("precipitation", RAIN_KEY)
    hourly = db.load_obs_hourly(rain_key, start, end)
    notes = [f"Observed rain from `{rain_key}`"
             + (" — a nearby weather station, not the house gauge." if rain_key.startswith("pws_") else ".")]
    if hourly.empty:
        notes.append(f"No hourly observations for `{rain_key}` in this period — nothing can be scored. "
                     "Check that the sensor is reporting and that `nevis rollup` has run.")
        md = render_markdown({}, settings, start, end, notes)
    else:
        if (~hourly["complete"]).mean() > 0.01:
            notes.append(f"{(~hourly['complete']).mean():.1%} of hours are incompletely observed and excluded.")
        model_fc = {m: db.load_forecast_values(m, "precipitation", start, end) for m in settings.open_meteo.models}
        for m, fc in model_fc.items():
            if fc.empty:
                notes.append(f"No logged forecasts for {m} in this period.")
        results = {w.name: score_window(hourly, model_fc, w, settings) for w in settings.verification.windows}
        md = render_markdown(results, settings, start, end, notes)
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
