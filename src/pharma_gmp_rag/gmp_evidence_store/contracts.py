"""Public contracts for GMP compliance verification reports and WAL replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..clause_ground_check.contracts import DraftClaim
from ..qa_turn_resolver.contracts import TurnMemoryEntry
from ..suite_clearance_acl.contracts import SuiteCredential


@dataclass(frozen=True)
class ComplianceSessionInput:
    """Full input payload for a single GMP deviation QA compliance verification turn."""

    audit_id: str
    session_id: str
    turn_idx: int
    utterance: str
    credential: SuiteCredential
    query_ts: str
    draft_claims: tuple[DraftClaim, ...]
    history: tuple[TurnMemoryEntry, ...] = field(default_factory=tuple)
    top_k: int = 6


@dataclass(frozen=True)
class ComplianceVerificationReport:
    """End-to-end compliance report combining turn resolution, retrieval, grounding, and WAL seq."""

    audit_id: str
    session_id: str
    turn_idx: int
    operator_id: str
    suite_code: str
    query_ts: str
    rewritten_query: str
    grounded_pass: bool
    wal_seq: int
    retrieval: dict[str, Any]
    grounding: dict[str, Any]
    turn_resolution: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "turn_idx": self.turn_idx,
            "operator_id": self.operator_id,
            "suite_code": self.suite_code,
            "query_ts": self.query_ts,
            "rewritten_query": self.rewritten_query,
            "grounded_pass": self.grounded_pass,
            "wal_seq": self.wal_seq,
            "turn_resolution": self.turn_resolution,
            "retrieval": self.retrieval,
            "grounding": self.grounding,
        }


@dataclass(frozen=True)
class AuditReplayDiff:
    """Comparison between historical audit grounding outcome and current SOP chain replay."""

    audit_id: str
    original_pass: bool
    replayed_pass: bool
    drift_detected: bool
    original_grounded_count: int
    replayed_grounded_count: int
    newly_blocked_reasons: tuple[str, ...]
    replay_ts: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "original_pass": self.original_pass,
            "replayed_pass": self.replayed_pass,
            "drift_detected": self.drift_detected,
            "original_grounded_count": self.original_grounded_count,
            "replayed_grounded_count": self.replayed_grounded_count,
            "newly_blocked_reasons": list(self.newly_blocked_reasons),
            "replay_ts": self.replay_ts,
        }
