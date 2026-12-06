"""Service facade for workshop suite clearance ACL pre-filtering."""

from __future__ import annotations

from .clearance_matrix import (
    DEFAULT_SUITE_HIERARCHY,
    audit_prefilter_candidates,
    build_prefilter_spec,
    evaluate_clause_access,
)
from .contracts import AclFilterAudit, ClearanceDecision, PreFilterSpec, SuiteCredential


class SuiteClearanceService:
    """Enforces suite-clearance isolation and pre-retrieval ACL predicates."""

    def __init__(self, hierarchy: dict[str, tuple[str, ...]] | None = None) -> None:
        self.hierarchy = hierarchy or dict(DEFAULT_SUITE_HIERARCHY)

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
