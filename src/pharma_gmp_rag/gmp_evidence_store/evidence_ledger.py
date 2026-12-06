"""End-to-end compliance pipeline orchestrator and historical replay verifier."""

from __future__ import annotations

from ..batch_doc_retriever.contracts import RetrievalRequest
from ..batch_doc_retriever.service import BatchDocRetrieverService
from ..clause_ground_check.contracts import DraftClaim
from ..clause_ground_check.service import ClauseGroundCheckService
from ..core.gmp_sqlite import GmpLedgerStore
from ..qa_turn_resolver.contracts import TurnMemoryEntry
from ..qa_turn_resolver.service import QaTurnResolverService
from ..sop_version_chain.service import SopVersionChainService
from ..suite_clearance_acl.contracts import SuiteCredential
from .contracts import (
    AuditReplayDiff,
    ComplianceSessionInput,
    ComplianceVerificationReport,
)


def execute_compliance_pipeline(
    session_input: ComplianceSessionInput,
    store: GmpLedgerStore,
    turn_service: QaTurnResolverService,
    chain_service: SopVersionChainService,
    retriever_service: BatchDocRetrieverService,
    ground_service: ClauseGroundCheckService,
    persist: bool = True,
) -> ComplianceVerificationReport:
    """Run turn resolution -> ACL/window pre-filtered retrieval -> sentence grounding -> WAL write."""
    resolved = turn_service.resolve(
        session_id=session_input.session_id,
        turn_idx=session_input.turn_idx,
        utterance=session_input.utterance,
        history=list(session_input.history),
    )

    req = RetrievalRequest(
        query_text=resolved.rewritten_query,
        query_terms=resolved.query_terms,
        credential=session_input.credential,
        query_ts=session_input.query_ts,
        top_k=session_input.top_k,
    )
    bundle = retriever_service.retrieve(req)

    raw_bodies: dict[str, str] = {}
    for hit in bundle.hits:
        if hit.rev_id not in raw_bodies:
            rev_row = chain_service.get_revision(hit.rev_id)
            if rev_row is not None:
                raw_bodies[hit.rev_id] = str(rev_row["body_text"])

    active_ids = {h.clause_id for h in bundle.hits}
    disallowed = [c for c in store.fetch_all_clauses() if c["clause_id"] not in active_ids]

    ground_report = ground_service.verify_claims(
        claims=list(session_input.draft_claims),
        bundle=bundle,
        raw_body_by_rev=raw_bodies,
        disallowed_clauses=disallowed,
    )

    report_payload = {
        "input": {
            "audit_id": session_input.audit_id,
            "session_id": session_input.session_id,
            "turn_idx": session_input.turn_idx,
            "utterance": session_input.utterance,
            "operator_id": session_input.credential.operator_id,
            "role": session_input.credential.role,
            "primary_suite": session_input.credential.primary_suite,
            "max_tier": session_input.credential.max_tier,
            "query_ts": session_input.query_ts,
            "top_k": session_input.top_k,
            "history": [
                {
                    "turn_idx": h.turn_idx,
                    "utterance": h.utterance,
                    "suite_code": h.suite_code,
                    "extracted_entities": dict(h.extracted_entities),
                }
                for h in session_input.history
            ],
            "draft_claims": [
                {
                    "sentence_idx": c.sentence_idx,
                    "claim_text": c.claim_text,
                    "cited_rev_id": c.cited_rev_id,
                }
                for c in session_input.draft_claims
            ],
        },
        "turn_resolution": resolved.to_dict(),
        "retrieval": bundle.to_dict(),
        "grounding": ground_report.to_dict(),
    }

    wal_seq = 0
    if persist:
        wal_seq = store.save_audit_record(
            {
                "audit_id": session_input.audit_id,
                "session_id": session_input.session_id,
                "turn_idx": session_input.turn_idx,
                "operator_id": session_input.credential.operator_id,
                "suite_code": session_input.credential.primary_suite,
                "query_ts": session_input.query_ts,
                "rewritten_query": resolved.rewritten_query,
                "grounded_pass": ground_report.passed,
                "blocked_count": ground_report.rejected_count + len(bundle.blocked_retired),
                "report": report_payload,
            }
        )

    return ComplianceVerificationReport(
        audit_id=session_input.audit_id,
        session_id=session_input.session_id,
        turn_idx=session_input.turn_idx,
        operator_id=session_input.credential.operator_id,
        suite_code=session_input.credential.primary_suite,
        query_ts=session_input.query_ts,
        rewritten_query=resolved.rewritten_query,
        grounded_pass=ground_report.passed,
        wal_seq=wal_seq,
        retrieval=bundle.to_dict(),
        grounding=ground_report.to_dict(),
        turn_resolution=resolved.to_dict(),
    )


def replay_audit_record(
    audit_id: str,
    replay_ts: str | None,
    store: GmpLedgerStore,
    turn_service: QaTurnResolverService,
    chain_service: SopVersionChainService,
    retriever_service: BatchDocRetrieverService,
    ground_service: ClauseGroundCheckService,
) -> AuditReplayDiff:
    """Replay a recorded QA compliance audit against current SOP state and report drift."""
    saved = store.fetch_audit_record(audit_id)
    if saved is None:
        raise ValueError(f"Audit record not found: {audit_id}")
    payload = saved["report"]
    inp = payload["input"]
    effective_ts = replay_ts or str(inp["query_ts"])

    history = tuple(
        TurnMemoryEntry(
            turn_idx=int(h["turn_idx"]),
            utterance=str(h["utterance"]),
            suite_code=str(h.get("suite_code", "")),
            extracted_entities=dict(h.get("extracted_entities", {})),
        )
        for h in inp.get("history", [])
    )
    claims = tuple(
        DraftClaim(
            sentence_idx=int(c["sentence_idx"]),
            claim_text=str(c["claim_text"]),
            cited_rev_id=c.get("cited_rev_id"),
        )
        for c in inp.get("draft_claims", [])
    )
    cred = SuiteCredential(
        operator_id=str(inp["operator_id"]),
        role=str(inp["role"]),
        primary_suite=str(inp["primary_suite"]),
        max_tier=int(inp["max_tier"]),
    )

    replayed = execute_compliance_pipeline(
        ComplianceSessionInput(
            audit_id=f"{audit_id}::replay",
            session_id=str(inp["session_id"]),
            turn_idx=int(inp["turn_idx"]),
            utterance=str(inp["utterance"]),
            credential=cred,
            query_ts=effective_ts,
            draft_claims=claims,
            history=history,
            top_k=int(inp.get("top_k", 6)),
        ),
        store=store,
        turn_service=turn_service,
        chain_service=chain_service,
        retriever_service=retriever_service,
        ground_service=ground_service,
        persist=False,
    )

    orig_ground = payload["grounding"]
    new_ground = replayed.grounding
    reasons = tuple(
        f"{f['reason_code']}:{f['detail']}" for f in new_ground.get("failures", [])
    )
    orig_pass = bool(orig_ground["passed"])
    rep_pass = bool(new_ground["passed"])
    orig_cnt = int(orig_ground["grounded_count"])
    rep_cnt = int(new_ground["grounded_count"])
    return AuditReplayDiff(
        audit_id=audit_id,
        original_pass=orig_pass,
        replayed_pass=rep_pass,
        drift_detected=(orig_pass != rep_pass) or (orig_cnt != rep_cnt),
        original_grounded_count=orig_cnt,
        replayed_grounded_count=rep_cnt,
        newly_blocked_reasons=reasons,
        replay_ts=effective_ts,
    )
