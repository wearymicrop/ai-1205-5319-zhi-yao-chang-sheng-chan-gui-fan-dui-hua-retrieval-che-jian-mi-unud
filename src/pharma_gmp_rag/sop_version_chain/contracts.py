"""Public contracts for SOP supersession chains and UTC effective intervals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class IntervalOverlapError(ValueError):
    """Raised when two revisions in the same doc_family have overlapping [effective_from, retired_at) windows."""


@dataclass(frozen=True)
class SopRevisionSpec:
    """Input specification for registering a new pharmaceutical SOP revision."""

    rev_id: str
    doc_family: str
    version_num: int
    prev_rev_id: str | None
    lifecycle_state: str
    effective_from: str
    retired_at: str | None
    suite_clearance: str
    security_tier: int
    title: str
    body_text: str


@dataclass(frozen=True)
class ClauseDraft:
    """Sentence-level clause extracted with exact raw Unicode offsets."""

    clause_id: str
    rev_id: str
    seq_no: int
    char_start: int
    char_end: int
    clause_text: str
    sparse_tf: dict[str, int]
    dense_vec: tuple[float, ...]


@dataclass(frozen=True)
class SupersessionLink:
    """Directed edge in a doc_family revision chain."""

    rev_id: str
    prev_rev_id: str | None
    version_num: int
    lifecycle_state: str
    effective_from: str
    retired_at: str | None


@dataclass(frozen=True)
class ActiveWindowCheck:
    """Result of point-in-time validity evaluation against [effective_from, retired_at)."""

    rev_id: str
    query_ts: str
    within_interval: bool
    lifecycle_state: str
    reason_code: str


@dataclass(frozen=True)
class ChainAuditReport:
    """Integrity audit across all revisions of a doc_family."""

    doc_family: str
    revision_count: int
    active_rev_ids: tuple[str, ...]
    has_cycle: bool
    overlapping_pairs: tuple[tuple[str, str], ...]
    ordered_links: tuple[SupersessionLink, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_family": self.doc_family,
            "revision_count": self.revision_count,
            "active_rev_ids": list(self.active_rev_ids),
            "has_cycle": self.has_cycle,
            "overlapping_pairs": [list(p) for p in self.overlapping_pairs],
            "ordered_links": [
                {
                    "rev_id": l.rev_id,
                    "prev_rev_id": l.prev_rev_id,
                    "version_num": l.version_num,
                    "lifecycle_state": l.lifecycle_state,
                    "effective_from": l.effective_from,
                    "retired_at": l.retired_at,
                }
                for l in self.ordered_links
            ],
        }
