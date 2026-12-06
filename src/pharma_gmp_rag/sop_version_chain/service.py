"""Service facade for SOP supersession chains, interval checks, and CAS transitions."""

from __future__ import annotations

from typing import Any

from ..core.gmp_sqlite import GmpLedgerStore
from .chain_ledger import (
    detect_chain_issues,
    evaluate_window,
    split_clauses_with_offsets,
    validate_new_revision_window,
)
from .contracts import ActiveWindowCheck, ChainAuditReport, SopRevisionSpec


class SopVersionChainService:
    """Manages SOP linked-chain versions, UTC effective windows, and WAL registration."""

    def __init__(self, store: GmpLedgerStore) -> None:
        self.store = store

    def register_revision(self, spec: SopRevisionSpec) -> dict[str, Any]:
        existing = self.store.list_revisions(spec.doc_family)
        validate_new_revision_window(spec, existing)
        if spec.prev_rev_id and all(r["rev_id"] != spec.prev_rev_id for r in existing):
            raise ValueError(f"Missing predecessor revision {spec.prev_rev_id} for {spec.rev_id}")
        drafts = split_clauses_with_offsets(spec.rev_id, spec.body_text)
        clause_dicts = [
            {
                "clause_id": c.clause_id,
                "rev_id": c.rev_id,
                "seq_no": c.seq_no,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "clause_text": c.clause_text,
                "sparse_tf": c.sparse_tf,
                "dense_vec": list(c.dense_vec),
            }
            for c in drafts
        ]
        wal_seq = self.store.upsert_revision(
            {
                "rev_id": spec.rev_id,
                "doc_family": spec.doc_family,
                "version_num": spec.version_num,
                "prev_rev_id": spec.prev_rev_id,
                "lifecycle_state": spec.lifecycle_state,
                "effective_from": spec.effective_from,
                "retired_at": spec.retired_at,
                "suite_clearance": spec.suite_clearance,
                "security_tier": spec.security_tier,
                "title": spec.title,
                "body_text": spec.body_text,
            },
            clause_dicts,
        )
        return {
            "rev_id": spec.rev_id,
            "doc_family": spec.doc_family,
            "clauses_indexed": len(clause_dicts),
            "wal_seq": wal_seq,
        }

    def transition_revision(
        self,
        rev_id: str,
        expected_lock_seq: int,
        new_state: str,
        retired_at: str | None = None,
        supersede_prev: bool = True,
    ) -> dict[str, Any]:
        current = self.store.fetch_revision(rev_id)
        if current is None:
            raise ValueError(f"Revision not found: {rev_id}")
        if new_state == "EFFECTIVE":
            siblings = [
                r
                for r in self.store.list_revisions(str(current["doc_family"]))
                if r["rev_id"] != rev_id and r["rev_id"] != current.get("prev_rev_id")
            ]
            validate_new_revision_window(
                SopRevisionSpec(
                    rev_id=str(current["rev_id"]),
                    doc_family=str(current["doc_family"]),
                    version_num=int(current["version_num"]),
                    prev_rev_id=current.get("prev_rev_id"),
                    lifecycle_state="EFFECTIVE",
                    effective_from=str(current["effective_from"]),
                    retired_at=retired_at or current.get("retired_at"),
                    suite_clearance=str(current["suite_clearance"]),
                    security_tier=int(current["security_tier"]),
                    title=str(current["title"]),
                    body_text=str(current["body_text"]),
                ),
                siblings,
            )
        prev_id = current.get("prev_rev_id") if (supersede_prev and new_state == "EFFECTIVE") else None
        return self.store.cas_transition_revision(
            rev_id=rev_id,
            expected_lock_seq=expected_lock_seq,
            new_state=new_state,
            retired_at=retired_at,
            supersede_prev_id=str(prev_id) if prev_id else None,
        )

    def audit_family(self, doc_family: str) -> ChainAuditReport:
        rows = self.store.list_revisions(doc_family)
        return detect_chain_issues(doc_family, rows)

    def check_point_in_time(self, rev_id: str, query_ts: str) -> ActiveWindowCheck:
        row = self.store.fetch_revision(rev_id)
        if row is None:
            raise ValueError(f"Unknown rev_id: {rev_id}")
        return evaluate_window(row, query_ts)

    def get_revision(self, rev_id: str) -> dict[str, Any] | None:
        return self.store.fetch_revision(rev_id)

    def resolve_latest_effective(self, doc_family: str, query_ts: str) -> dict[str, Any] | None:
        rows = self.store.list_revisions(doc_family)
        candidates = [r for r in rows if evaluate_window(r, query_ts).within_interval]
        if not candidates:
            return None
        candidates.sort(key=lambda r: int(r["version_num"]), reverse=True)
        return candidates[0]
