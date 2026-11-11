"""Gap report: how complete is the observation record?

Missing = time not covered by a live session or a successful backfill, plus,
per entity, time spent in an unavailable/unknown state while covered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from nevis_forecast.obs.series import covered_seconds, uncovered


@dataclass
class GapReport:
    start: datetime
    end: datetime
    ingest_missing_fraction: float
    ingest_gaps: list[tuple[datetime, datetime]]
    entity_unavailable_fraction: dict[str, float] = field(default_factory=dict)
    threshold: float = 0.01
    # Entities whose first-ever reading falls inside the window (newly added
    # sensors): measured from that reading, and listed so it's visible.
    entity_since: dict[str, datetime] = field(default_factory=dict)

    @property
    def worst_fraction(self) -> float:
        vals = [self.ingest_missing_fraction, *self.entity_unavailable_fraction.values()]
        return max(vals) if vals else 1.0

    @property
    def passed(self) -> bool:
        return self.worst_fraction < self.threshold

    def to_markdown(self) -> str:
        lines = [
            f"# Gap report {self.start:%Y-%m-%d %H:%M} → {self.end:%Y-%m-%d %H:%M} UTC",
            "",
            f"**{'PASS' if self.passed else 'FAIL'}** — worst missing fraction "
            f"{self.worst_fraction:.2%} (limit {self.threshold:.0%})",
            "",
            f"Ingest not covered: {self.ingest_missing_fraction:.2%} across {len(self.ingest_gaps)} gap(s)",
        ]
        for s, e in self.ingest_gaps[:50]:
            lines.append(f"- {s:%Y-%m-%d %H:%M} → {e:%Y-%m-%d %H:%M} ({(e - s).total_seconds() / 60:.0f} min)")
        lines += ["", "| entity | unavailable while covered |", "|---|---|"]
        for k, v in sorted(self.entity_unavailable_fraction.items(), key=lambda kv: -kv[1]):
            since = self.entity_since.get(k)
            note = f" (new: since {since:%Y-%m-%d %H:%M})" if since else ""
            lines.append(f"| {k}{note} | {v:.2%} |")
        return "\n".join(lines) + "\n"


def first_seen(obs: pd.DataFrame, start: datetime) -> datetime | None:
    """The entity's first-ever reading, if it falls after `start`. The
    loader always includes the last reading before the window, so a first
    reading inside the window means the sensor is new, not that data is
    missing — time the system itself wasn't listening is counted by ingest
    coverage instead."""
    if obs.empty:
        return None
    t = pd.Timestamp(obs["ts"].min())
    return t.to_pydatetime() if t > pd.Timestamp(start) else None


def unavailable_fraction(obs: pd.DataFrame, start: datetime, end: datetime) -> float:
    """Fraction of the window during which the entity's latest state was
    non-numeric (unavailable). obs: ts, value — including one row before
    start as baseline. For a new entity the window starts at its first
    reading. No data at all counts as fully unavailable."""
    if obs.empty:
        return 1.0
    obs = obs.sort_values("ts")
    since = first_seen(obs, start)
    start_ts, end_ts = pd.Timestamp(since or start), pd.Timestamp(end)
    total = (end_ts - start_ts).total_seconds()
    bad = 0.0
    ts = list(obs["ts"]) + [end_ts]
    vals = list(obs["value"])
    for i, v in enumerate(vals):
        lo, hi = max(ts[i], start_ts), min(ts[i + 1], end_ts)
        if hi > lo and pd.isna(v):
            bad += (hi - lo).total_seconds()
    return bad / total if total > 0 else 0.0


def build_report(coverage: list[tuple[datetime, datetime]], per_entity: dict[str, pd.DataFrame],
                 start: datetime, end: datetime, threshold: float) -> GapReport:
    total = (end - start).total_seconds()
    cov = covered_seconds(coverage, start, end)
    return GapReport(
        start=start,
        end=end,
        ingest_missing_fraction=1 - cov / total if total else 0.0,
        ingest_gaps=uncovered(coverage, start, end),
        entity_unavailable_fraction={k: unavailable_fraction(df, start, end) for k, df in per_entity.items()},
        threshold=threshold,
        entity_since={k: t for k, df in per_entity.items() if (t := first_seen(df, start)) is not None},
    )
