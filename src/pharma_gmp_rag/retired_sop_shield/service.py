"""Service facade for blocking retired and superseded SOP citations."""

from __future__ import annotations

from typing import Any

from ..sop_version_chain.service import SopVersionChainService
from .contracts import ShieldBatchReport, ShieldPolicy, ShieldVerdict
from .obsolete_guard import screen_clause_candidates, verify_single_citation


class RetiredSopShieldService:
    """Intercepts retired, superseded, and out-of-window SOP revisions."""

    def __init__(
        self,
        chain_service: SopVersionChainService,
        policy: ShieldPolicy | None = None,
    ) -> None:
        self.chain_service = chain_service
        self.policy = policy or ShieldPolicy()

    def filter_active_clauses(
        self,
        clauses: list[dict[str, Any]],
        query_ts: str,
    ) -> tuple[list[dict[str, Any]], ShieldBatchReport]:
        return screen_clause_candidates(
            clauses=clauses,
            query_ts=query_ts,
            chain_service=self.chain_service,
            policy=self.policy,
        )

    def check_citation(self, rev_id: str, clause_id: str, query_ts: str) -> ShieldVerdict:
        return verify_single_citation(
            rev_id=rev_id,
            clause_id=clause_id,
            query_ts=query_ts,
            chain_service=self.chain_service,
            policy=self.policy,
        )
