"""Service facade for GMP compliance verification and WAL replay auditing."""

from __future__ import annotations

from typing import Any

from ..batch_doc_retriever.service import BatchDocRetrieverService
from ..clause_ground_check.service import ClauseGroundCheckService
from ..core.gmp_sqlite import GmpLedgerStore
from ..qa_turn_resolver.service import QaTurnResolverService
from ..sop_version_chain.service import SopVersionChainService
from .contracts import (
    AuditReplayDiff,
    ComplianceSessionInput,
    ComplianceVerificationReport,
)
from .evidence_ledger import execute_compliance_pipeline, replay_audit_record


class GmpEvidenceStoreService:
    """High-level coordinator logging GMP compliance reports to SQLite WAL."""

    def __init__(
        self,
        store: GmpLedgerStore,
        turn_service: QaTurnResolverService,
        chain_service: SopVersionChainService,
        retriever_service: BatchDocRetrieverService,
        ground_service: ClauseGroundCheckService,
    ) -> None:
        self.store = store
        self.turn_service = turn_service
        self.chain_service = chain_service
        self.retriever_service = retriever_service
        self.ground_service = ground_service

    def verify_and_record(self, session_input: ComplianceSessionInput) -> ComplianceVerificationReport:
        return execute_compliance_pipeline(
            session_input=session_input,
            store=self.store,
            turn_service=self.turn_service,
            chain_service=self.chain_service,
            retriever_service=self.retriever_service,
            ground_service=self.ground_service,
            persist=True,
        )

    def replay_audit(self, audit_id: str, replay_ts: str | None = None) -> AuditReplayDiff:
        return replay_audit_record(
            audit_id=audit_id,
            replay_ts=replay_ts,
            store=self.store,
            turn_service=self.turn_service,
            chain_service=self.chain_service,
            retriever_service=self.retriever_service,
            ground_service=self.ground_service,
        )

    def get_audit(self, audit_id: str) -> dict[str, Any] | None:
        return self.store.fetch_audit_record(audit_id)

    def recent_wal_events(self, limit: int = 25) -> list[dict[str, Any]]:
        return self.store.list_wal_events(limit=limit)
