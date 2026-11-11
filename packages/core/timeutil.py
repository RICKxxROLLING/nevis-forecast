"""Everything is UTC. These helpers refuse naive datetimes rather than guess."""

from __future__ import annotations

from datetime import UTC, datetime


def utcnow() -> datetime:
    return datetime.now(UTC)


def ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError(f"naive datetime {dt!r}; all timestamps must carry a zone")
    return dt.astimezone(UTC)


def parse_ts(s: str) -> datetime:
    """Parse an ISO-8601 timestamp as HA emits it, returning aware UTC."""
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return ensure_utc(datetime.fromisoformat(s))


def iso(dt: datetime) -> str:
    return ensure_utc(dt).isoformat()
