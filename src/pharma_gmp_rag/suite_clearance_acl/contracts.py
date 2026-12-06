"""Public contracts for pharmaceutical suite clearance and ACL pre-filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DelegatedGrant:
    """Time-bounded temporary clearance grant for cross-suite deviation audit.

    ``grant_id`` binds the grant to a (possibly revoked) delegation order. A
    revoked grant is filtered out of the *live* credential view but remains
    reconstructable from the audited delegation snapshot for point-in-time
    replay.
    """

    suite_code: str
    granted_at: str
    expires_at: str
    max_tier: int = 2
    grant_id: str = ""
    operator_id: str = ""
    revoked_at: str | None = None
    revoked_by: str = ""


@dataclass(frozen=True)
class DelegationOrder:
    """A registered cross-suite temporary delegation order (the delegation slip).

    The order is the authoritative record. It carries its own security tier
    ceiling (``max_tier``) which may exceed the operator's post tier; an active
    order opens that ceiling for the delegated suite only, never globally.
    """

    grant_id: str
    operator_id: str
    suite_code: str
    granted_at: str
    expires_at: str
    max_tier: int
    issued_by: str = ""
    reason: str = ""


@dataclass(frozen=True)
class RevocationRecord:
    """Irrevocable audit fact that a delegation order was revoked at a UTC instant."""

    grant_id: str
    revoked_at: str
    revoked_by: str
    reason: str = ""


@dataclass(frozen=True)
class DelegationView:
    """Point-in-time resolved state of a single delegation order."""

    order: DelegationOrder
    revoked: bool
    revoked_at: str | None
    revoked_by: str
    active_at_query: bool

    def to_grant(self) -> DelegatedGrant:
        return DelegatedGrant(
            suite_code=self.order.suite_code,
            granted_at=self.order.granted_at,
            expires_at=self.order.expires_at,
            max_tier=int(self.order.max_tier),
            grant_id=self.order.grant_id,
            operator_id=self.order.operator_id,
            revoked_at=self.revoked_at,
            revoked_by=self.revoked_by,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "grant_id": self.order.grant_id,
            "operator_id": self.order.operator_id,
            "suite_code": self.order.suite_code,
            "granted_at": self.order.granted_at,
            "expires_at": self.order.expires_at,
            "max_tier": int(self.order.max_tier),
            "issued_by": self.order.issued_by,
            "reason": self.order.reason,
            "revoked": self.revoked,
            "revoked_at": self.revoked_at,
            "revoked_by": self.revoked_by,
            "active_at_query": self.active_at_query,
        }


@dataclass(frozen=True)
class DelegationSnapshot:
    """Frozen audit snapshot of delegation orders and revocations at query time.

    Persisted inside the compliance report so that a later revocation cannot
    retroactively invalidate a delegation that was valid when the verdict was
    produced.
    """

    query_ts: str
    registry_revision: int
    views: tuple[DelegationView, ...] = field(default_factory=tuple)

    def active_grants(self) -> tuple[DelegatedGrant, ...]:
        return tuple(v.to_grant() for v in self.views if v.active_at_query)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_ts": self.query_ts,
            "registry_revision": int(self.registry_revision),
            "views": [v.to_dict() for v in self.views],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DelegationSnapshot":
        views: list[DelegationView] = []
        for raw in payload.get("views", []):
            order = DelegationOrder(
                grant_id=str(raw["grant_id"]),
                operator_id=str(raw.get("operator_id", "")),
                suite_code=str(raw["suite_code"]),
                granted_at=str(raw["granted_at"]),
                expires_at=str(raw["expires_at"]),
                max_tier=int(raw["max_tier"]),
                issued_by=str(raw.get("issued_by", "")),
                reason=str(raw.get("reason", "")),
            )
            views.append(
                DelegationView(
                    order=order,
                    revoked=bool(raw.get("revoked", False)),
                    revoked_at=raw.get("revoked_at"),
                    revoked_by=str(raw.get("revoked_by", "")),
                    active_at_query=bool(raw.get("active_at_query", False)),
                )
            )
        return cls(
            query_ts=str(payload.get("query_ts", "")),
            registry_revision=int(payload.get("registry_revision", 0)),
            views=tuple(views),
        )


@dataclass(frozen=True)
class SuiteCredential:
    """Operator credential binding primary workshop suite and security tier."""

    operator_id: str
    role: str
    primary_suite: str
    max_tier: int
    delegated_grants: tuple[DelegatedGrant, ...] = field(default_factory=tuple)
    # Frozen snapshot used for point-in-time audit replay; when present it is
    # authoritative over the live registry/current grant state.
    delegation_snapshot: DelegationSnapshot | None = None


@dataclass(frozen=True)
class PreFilterSpec:
    """Immutable storage-boundary ACL predicate used prior to retrieval ranking."""

    operator_id: str
    allowed_suites: tuple[str, ...]
    max_tier: int
    acl_digest: str
    expired_delegations: tuple[str, ...] = field(default_factory=tuple)
    revoked_delegations: tuple[str, ...] = field(default_factory=tuple)
    # Per-suite effective ceiling. The same ceiling adjudicates single-clause
    # access, so pre-filtering can never strip a clause that would be allowed.
    effective_tier_by_suite: dict[str, int] = field(default_factory=dict)
    delegation_snapshot: DelegationSnapshot | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator_id": self.operator_id,
            "allowed_suites": list(self.allowed_suites),
            "max_tier": self.max_tier,
            "acl_digest": self.acl_digest,
            "expired_delegations": list(self.expired_delegations),
            "revoked_delegations": list(self.revoked_delegations),
            "effective_tier_by_suite": dict(self.effective_tier_by_suite),
            "delegation_snapshot": self.delegation_snapshot.to_dict()
            if self.delegation_snapshot is not None
            else None,
        }


@dataclass(frozen=True)
class ClearanceDecision:
    """Authorization verdict for a single SOP revision or clause under operator credential."""

    allowed: bool
    reason_code: str
    operator_id: str
    target_suite: str
    target_tier: int
    effective_tier: int = 0
    grant_id: str = ""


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
            "revoked_delegations": list(self.pre_filter.revoked_delegations),
            "effective_tier_by_suite": dict(self.pre_filter.effective_tier_by_suite),
            "total_candidates": self.total_candidates,
            "permitted_count": self.permitted_count,
            "denied_rev_ids": list(self.denied_rev_ids),
            "denial_reasons": dict(self.denial_reasons),
        }
