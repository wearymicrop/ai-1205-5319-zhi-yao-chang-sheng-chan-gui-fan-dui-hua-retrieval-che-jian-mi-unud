"""Public contracts for hybrid GMP clause retrieval and cache key binding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..retired_sop_shield.contracts import InterceptedCitation
from ..suite_clearance_acl.contracts import SuiteCredential


@dataclass(frozen=True)
class PolicyConfig:
    """Retrieval fusion and calibration hyperparameters."""

    code_version: str = "0.1.0"
    rrf_k: int = 60
    dense_weight: float = 0.48
    lexical_weight: float = 0.52
    bm25_k1: float = 1.35
    bm25_b: float = 0.75
    softmax_temperature: float = 0.65
    top_k_default: int = 6
    cache_max_entries: int = 256


@dataclass(frozen=True)
class RetrievalRequest:
    """Single pre-filtered retrieval request bound to operator ACL and query UTC timestamp."""

    query_text: str
    query_terms: tuple[str, ...]
    credential: SuiteCredential
    query_ts: str
    top_k: int = 6


@dataclass(frozen=True)
class ScoredClauseHit:
    """Single retrieved active GMP clause with decomposed lexical, dense, and RRF scores."""

    clause_id: str
    rev_id: str
    doc_family: str
    suite_clearance: str
    security_tier: int
    char_start: int
    char_end: int
    clause_text: str
    bm25_score: float
    dense_cosine: float
    rrf_score: float
    calibrated_prob: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "rev_id": self.rev_id,
            "doc_family": self.doc_family,
            "suite_clearance": self.suite_clearance,
            "security_tier": self.security_tier,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "clause_text": self.clause_text,
            "bm25_score": self.bm25_score,
            "dense_cosine": self.dense_cosine,
            "rrf_score": self.rrf_score,
            "calibrated_prob": self.calibrated_prob,
        }


@dataclass(frozen=True)
class RetrievalBundle:
    """Complete pre-filtered retrieval response including cache provenance and blocked notices."""

    cache_key: str
    cache_hit: bool
    acl_digest: str
    corpus_digest: str
    policy_digest: str
    query_ts: str
    prefiltered_count: int
    active_count: int
    hits: tuple[ScoredClauseHit, ...] = field(default_factory=tuple)
    blocked_retired: tuple[InterceptedCitation, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "acl_digest": self.acl_digest,
            "corpus_digest": self.corpus_digest,
            "policy_digest": self.policy_digest,
            "query_ts": self.query_ts,
            "prefiltered_count": self.prefiltered_count,
            "active_count": self.active_count,
            "hits": [h.to_dict() for h in self.hits],
            "blocked_retired": [b.to_dict() for b in self.blocked_retired],
        }
