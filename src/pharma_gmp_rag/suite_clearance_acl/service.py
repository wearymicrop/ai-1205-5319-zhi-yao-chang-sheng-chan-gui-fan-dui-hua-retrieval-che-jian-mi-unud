"""Service facade for workshop suite clearance ACL pre-filtering."""

from __future__ import annotations

from collections.abc import Callable

from .clearance_matrix import (
    DEFAULT_SUITE_HIERARCHY,
    audit_prefilter_candidates,
    build_prefilter_spec,
    evaluate_clause_access,
)
from .contracts import (
    AclFilterAudit,
    ClearanceDecision,
    DelegationOrder,
    DelegationSnapshot,
    PreFilterSpec,
    RevocationRecord,
    SuiteCredential,
)
from .delegation_registry import DelegationRegistry


class SuiteClearanceService:
    """Enforces suite-clearance isolation and pre-retrieval ACL predicates.

    A :class:`DelegationRegistry` backs live delegation orders and
    revocations. Credentials may either carry explicit grants (legacy /
    request-scoped path) or be resolved from the registry by operator id.
    Cache invalidation hooks registered on the registry fire immediately on
    issue/revoke so retrieval caches recompute rather than recall restricted
    clauses under a stale ACL digest.
    """

    def __init__(
        self,
        hierarchy: dict[str, tuple[str, ...]] | None = None,
        registry: DelegationRegistry | None = None,
    ) -> None:
        self.hierarchy = hierarchy or dict(DEFAULT_SUITE_HIERARCHY)
        self.registry = registry or DelegationRegistry()

    # ------------------------------------------------------------- delegation
    def register_invalidation_hook(self, hook: Callable[[str], None]) -> None:
        self.registry.add_invalidation_hook(hook)

    def issue_delegation(self, order: DelegationOrder) -> DelegationOrder:
        return self.registry.issue_order(order)

    def revoke_delegation(
        self,
        grant_id: str,
        revoked_at: str,
        revoked_by: str,
        reason: str = "",
    ) -> RevocationRecord:
        return self.registry.revoke_order(grant_id, revoked_at, revoked_by, reason)

    def credential_for(
        self,
        operator_id: str,
        role: str,
        primary_suite: str,
        max_tier: int,
        at_utc: str,
    ) -> SuiteCredential:
        """Build a live credential from registry grants at the query instant."""
        return SuiteCredential(
            operator_id=operator_id,
            role=role,
            primary_suite=primary_suite,
            max_tier=int(max_tier),
            delegated_grants=self.registry.grants_for(operator_id),
        )

    def delegation_snapshot(self, operator_id: str, query_ts: str) -> DelegationSnapshot:
        return self.registry.snapshot(operator_id, query_ts)

    def snapshot_credential(
        self,
        operator_id: str,
        role: str,
        primary_suite: str,
        max_tier: int,
        query_ts: str,
    ) -> SuiteCredential:
        """Build a credential frozen on the delegation snapshot for replay."""
        snapshot = self.registry.snapshot(operator_id, query_ts)
        return SuiteCredential(
            operator_id=operator_id,
            role=role,
            primary_suite=primary_suite,
            max_tier=int(max_tier),
            delegated_grants=tuple(v.to_grant() for v in snapshot.views),
            delegation_snapshot=snapshot,
        )

    # ------------------------------------------------------------- evaluation
    def compile_prefilter(self, credential: SuiteCredential, at_utc: str) -> PreFilterSpec:
        return build_prefilter_spec(credential, at_utc, hierarchy=self.hierarchy)

    def check_access(
        self,
        credential: SuiteCredential,
        target_suite: str,
        target_tier: int,
        at_utc: str,
    ) -> ClearanceDecision:
        return evaluate_clause_access(
            credential,
            target_suite=target_suite,
            target_tier=target_tier,
            at_utc=at_utc,
            hierarchy=self.hierarchy,
        )

    def prefilter_clauses(
        self,
        credential: SuiteCredential,
        candidates: list[dict[str, object]],
        at_utc: str,
    ) -> tuple[list[dict[str, object]], AclFilterAudit]:
        return audit_prefilter_candidates(
            credential,
            candidates=candidates,
            at_utc=at_utc,
            hierarchy=self.hierarchy,
        )
