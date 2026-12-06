"""Public contracts for pharmaceutical suite clearance and ACL pre-filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DelegatedGrant:
    """Time-bounded temporary clearance grant for cross-suite deviation audit."""

    suite_code: str
    granted_at: str
    expires_at: str
    max_tier: int = 2


@dataclass(frozen=True)
class SuiteCredential:
    """Operator credential binding primary workshop suite and security tier."""

    operator_id: str
    role: str
    primary_suite: str
    max_tier: int
    delegated_grants: tuple[DelegatedGrant, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PreFilterSpec:
    """Immutable storage-boundary ACL predicate used prior to retrieval ranking."""

    operator_id: str
    allowed_suites: tuple[str, ...]
    max_tier: int
    acl_digest: str
    expired_delegations: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ClearanceDecision:
    """Authorization verdict for a single SOP revision or clause under operator credential."""

    allowed: bool
    reason_code: str
    operator_id: str
    target_suite: str
    target_tier: int


@dataclass(frozen=True)
class AclFilterAudit:
    """Summary of pre-filter vs blocked unauthorized candidates."""

    pre_filter: PreFilterSpec
    total_candidates: int
    permitted_count: int
    denied_rev_ids: tuple[str, ...]
    denial_reasons: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator_id": self.pre_filter.operator_id,
            "allowed_suites": list(self.pre_filter.allowed_suites),
            "max_tier": self.pre_filter.max_tier,
            "acl_digest": self.pre_filter.acl_digest,
            "expired_delegations": list(self.pre_filter.expired_delegations),
            "total_candidates": self.total_candidates,
            "permitted_count": self.permitted_count,
            "denied_rev_ids": list(self.denied_rev_ids),
            "denial_reasons": dict(self.denial_reasons),
        }
