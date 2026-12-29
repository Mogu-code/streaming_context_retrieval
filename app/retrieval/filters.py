"""Filter + timestamp normalisation. All times are UTC epoch seconds internally; naive timestamps are interpreted as UTC.
(v0.2 compared naive and aware datetimes -> TypeError -> HTTP 500 for a naive client timestamp + tz-aware filter.)"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional


def parse_ts(v: Any) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    d = v if isinstance(v, datetime) else datetime.fromisoformat(str(v).strip().replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.timestamp()


def to_dt(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch, tz=timezone.utc)


@dataclass(frozen=True)
class Filters:
    speaker: Optional[str] = None
    before: Optional[float] = None
    after: Optional[float] = None

    def key(self) -> tuple:
        return (self.speaker, self.before, self.after)

    def ok(self, speaker: str, ts: float) -> bool:
        return ((self.speaker is None or speaker == self.speaker) and (self.before is None or ts < self.before)
                and (self.after is None or ts > self.after))

    @property
    def empty(self) -> bool:
        return self.speaker is None and self.before is None and self.after is None


def parse_filters(f: dict) -> Filters:
    """ValueError on unknown keys / unparsable timestamps (API -> HTTP 422)."""
    unknown = set(f) - {"speaker", "before", "after"}
    if unknown:
        raise ValueError(f"unsupported filter(s): {sorted(unknown)}")
    try:
        return Filters(f.get("speaker"), parse_ts(f["before"]) if "before" in f else None,
                       parse_ts(f["after"]) if "after" in f else None)
    except (TypeError, ValueError) as e:
        raise ValueError(f"bad filter timestamp: {e}") from e
