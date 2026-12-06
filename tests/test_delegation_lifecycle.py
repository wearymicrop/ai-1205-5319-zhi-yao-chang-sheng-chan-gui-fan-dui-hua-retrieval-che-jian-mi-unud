"""Integration tests for cross-suite delegation lifecycle: ceiling, cache, replay."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pharma_gmp_rag.batch_doc_retriever.contracts import RetrievalRequest
from pharma_gmp_rag.clause_ground_check import DraftClaim
from pharma_gmp_rag.cli import build_runtime, seed_sample_corpus
from pharma_gmp_rag.gmp_evidence_store import ComplianceSessionInput
from pharma_gmp_rag.qa_turn_resolver import QaTurnResolverService, TurnMemoryEntry
from pharma_gmp_rag.suite_clearance_acl import DelegationOrder


class TestDelegationLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.rt = build_runtime(Path(self.tmpdir.name) / "delegation.sqlite")
        seed_sample_corpus(self.rt)
        self.acl = self.rt["acl"]
        self.retriever = self.rt["retriever"]
        self.evidence = self.rt["evidence"]
        self.turn = QaTurnResolverService()
        # Warehouse clerk, post tier 1, gets an emergency sterile-fill tier-3
        # delegation whose tier exceeds the post tier.
        self.acl.issue_delegation(
            DelegationOrder(
                grant_id="DG-E2E-1",
                operator_id="OP-WH-415",
                suite_code="A_STERILE_FILL",
                granted_at="2026-06-15T08:00:00Z",
                expires_at="2026-06-15T18:00:00Z",
                max_tier=3,
                issued_by="QP",
                reason="emergency support",
            )
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _req(self, ts: str) -> RetrievalRequest:
        cred = self.acl.credential_for("OP-WH-415", "COLDCHAIN_CLERK", "D_WAREHOUSE", 1, ts)
        resolved = self.turn.resolve("S1", 1, "湿热灭菌釜F0值低于15.0分钟")
        return RetrievalRequest(
            resolved.rewritten_query, resolved.query_terms, cred, ts, 5
        )

    def test_delegated_high_tier_clause_survives_prefilter(self) -> None:
        # The sterile SOP is security_tier 3, above post tier 1; the active
        # delegation order must let it through the storage boundary and rank it.
        bundle = self.retriever.retrieve(self._req("2026-06-15T09:00:00Z"))
        suites = {h.suite_clearance for h in bundle.hits}
        self.assertIn("A_STERILE_FILL", suites)

    def test_revocation_immediately_invalidates_cache_and_recall(self) -> None:
        req_active = self._req("2026-06-15T09:00:00Z")
        first = self.retriever.retrieve(req_active)
        second = self.retriever.retrieve(req_active)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertGreater(len(self.retriever._cache), 0)  # noqa: SLF001

        self.acl.revoke_delegation("DG-E2E-1", "2026-06-15T10:00:00Z", "QP", "ended")
        # Cache is synchronously cleared on revocation.
        self.assertEqual(len(self.retriever._cache), 0)  # noqa: SLF001

        after = self.retriever.retrieve(self._req("2026-06-15T10:30:00Z"))
        self.assertFalse(after.cache_hit)
        self.assertTrue(all(h.suite_clearance != "A_STERILE_FILL" for h in after.hits))
        self.assertTrue(all(h.suite_clearance == "D_WAREHOUSE" for h in after.hits))

    def test_audit_snapshot_replays_valid_delegation_after_revocation(self) -> None:
        cred = self.acl.credential_for(
            "OP-WH-415", "COLDCHAIN_CLERK", "D_WAREHOUSE", 1, "2026-06-15T09:00:00Z"
        )
        report = self.evidence.verify_and_record(
            ComplianceSessionInput(
                audit_id="AUD-DEL-E2E",
                session_id="SESS-DEL",
                turn_idx=1,
                utterance="无菌灌装线灭菌釜F0值低于15.0分钟能否重灭菌放行？",
                credential=cred,
                query_ts="2026-06-15T09:00:00Z",
                draft_claims=(
                    DraftClaim(
                        1,
                        "湿热灭菌釜F0值低于15.0分钟时严禁直接重灭菌放行，必须锁定该批次并由质量受权人QP启动CAPA调查。",
                    ),
                ),
            )
        )
        self.assertTrue(report.grounded_pass)

        saved = self.evidence.get_audit("AUD-DEL-E2E")
        snapshot = saved["report"]["input"]["delegation_snapshot"]
        self.assertEqual(snapshot["views"][0]["grant_id"], "DG-E2E-1")
        self.assertTrue(snapshot["views"][0]["active_at_query"])

        # Revoke after the fact.
        self.acl.revoke_delegation("DG-E2E-1", "2026-06-15T10:00:00Z", "QP")

        # Replay at the original instant must keep the delegation effective.
        same = self.evidence.replay_audit("AUD-DEL-E2E")
        self.assertFalse(same.drift_detected)
        self.assertTrue(same.replayed_pass)

        # Forward replay at a later instant observes the revocation as drift.
        forward = self.evidence.replay_audit("AUD-DEL-E2E", replay_ts="2026-06-15T10:30:00Z")
        self.assertTrue(forward.drift_detected)
        self.assertFalse(forward.replayed_pass)
        self.assertTrue(any("CROSS_SUITE_ACL_VIOLATION" in r for r in forward.newly_blocked_reasons))

    def test_post_tier_still_caps_native_suite_under_delegation(self) -> None:
        # Delegation must not raise the warehouse ceiling; tier-1 post stays tier-1.
        cred = self.acl.credential_for(
            "OP-WH-415", "COLDCHAIN_CLERK", "D_WAREHOUSE", 1, "2026-06-15T09:00:00Z"
        )
        spec = self.acl.compile_prefilter(cred, "2026-06-15T09:00:00Z")
        self.assertEqual(spec.effective_tier_by_suite["D_WAREHOUSE"], 1)
        self.assertEqual(spec.effective_tier_by_suite["A_STERILE_FILL"], 3)
        # A hypothetical tier-2 warehouse clause stays denied even while the
        # sterile delegation (tier 3) is active.
        verdict = self.acl.check_access(cred, "D_WAREHOUSE", 2, "2026-06-15T09:00:00Z")
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.reason_code, "SECURITY_TIER_INSUFFICIENT")


if __name__ == "__main__":
    unittest.main()
