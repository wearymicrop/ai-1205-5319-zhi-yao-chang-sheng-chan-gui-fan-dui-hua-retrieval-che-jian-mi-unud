"""Public contracts for retired and out-of-window SOP interception."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ShieldPolicy:
    """Configuration governing retired/superseded SOP blocking and successor hints."""

    allow_superseded_historical_lookup: bool = False
    redirect_to_effective_successor: bool = True
    blocked_states: tuple[str, ...] = ("RETIRED", "SUPERSEDED", "DRAFT")


@dataclass(frozen=True)
class InterceptedCitation:
    """Ticket emitted whenever a retired, superseded, or out-of-window SOP is blocked."""

    rev_id: str
    doc_family: str
    lifecycle_state: str
    reason_code: str
    successor_rev_id: str | None
    query_ts: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rev_id": self.rev_id,
            "doc_family": self.doc_family,
            "lifecycle_state": self.lifecycle_state,
            "reason_code": self.reason_code,
            "successor_rev_id": self.successor_rev_id,
            "query_ts": self.query_ts,
        }


@dataclass(frozen=True)
class ShieldVerdict:
    """Per-clause screening outcome under point-in-time SOP lifecycle rules."""

    clause_id: str
    rev_id: str
    permitted: bool
    reason_code: str
    successor_rev_id: str | None = None


@dataclass(frozen=True)
class ShieldBatchReport:
    """Batch filtering audit separating active clauses from intercepted obsolete SOPs."""

    query_ts: str
    total_inspected: int
    active_count: int
    intercepted: tuple[InterceptedCitation, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_ts": self.query_ts,
            "total_inspected": self.total_inspected,
            "active_count": self.active_count,
            "intercepted": [item.to_dict() for item in self.intercepted],
        }
