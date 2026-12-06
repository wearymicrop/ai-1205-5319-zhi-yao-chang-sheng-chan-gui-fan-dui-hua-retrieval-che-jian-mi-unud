"""Public contracts for sentence-by-sentence GMP citation grounding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DraftClaim:
    """Single sentence claim in a deviation compliance response requiring SOP grounding."""

    sentence_idx: int
    claim_text: str
    cited_rev_id: str | None = None


@dataclass(frozen=True)
class GroundedSentence:
    """Verified sentence anchored to an active SOP clause with exact raw Unicode offsets."""

    sentence_idx: int
    claim_text: str
    clause_id: str
    rev_id: str
    char_start: int
    char_end: int
    overlap_ratio: float
    calibrated_prob: float
    exact_offset_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence_idx": self.sentence_idx,
            "claim_text": self.claim_text,
            "clause_id": self.clause_id,
            "rev_id": self.rev_id,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "overlap_ratio": self.overlap_ratio,
            "calibrated_prob": self.calibrated_prob,
            "exact_offset_verified": self.exact_offset_verified,
        }


@dataclass(frozen=True)
class VerificationFailure:
    """Structured rejection for an ungrounded, retired-SOP, or cross-suite claim."""

    sentence_idx: int
    claim_text: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence_idx": self.sentence_idx,
            "claim_text": self.claim_text,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ComplianceCheckReport:
    """Sentence-level GMP compliance grounding report."""

    passed: bool
    total_sentences: int
    grounded_count: int
    rejected_count: int
    grounded_sentences: tuple[GroundedSentence, ...] = field(default_factory=tuple)
    failures: tuple[VerificationFailure, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_sentences": self.total_sentences,
            "grounded_count": self.grounded_count,
            "rejected_count": self.rejected_count,
            "grounded_sentences": [g.to_dict() for g in self.grounded_sentences],
            "failures": [f.to_dict() for f in self.failures],
        }
