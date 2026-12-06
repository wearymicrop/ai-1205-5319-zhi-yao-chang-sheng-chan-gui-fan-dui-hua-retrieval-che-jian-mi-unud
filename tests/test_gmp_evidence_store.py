"""Unit tests for gmp_evidence_store subpackage (WAL persistence & replay drift)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pharma_gmp_rag.clause_ground_check import DraftClaim
from pharma_gmp_rag.cli import build_runtime, seed_sample_corpus
from pharma_gmp_rag.gmp_evidence_store import ComplianceSessionInput
from pharma_gmp_rag.qa_turn_resolver import TurnMemoryEntry
from pharma_gmp_rag.suite_clearance_acl import SuiteCredential


class TestGmpEvidenceStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.rt = build_runtime(Path(self.tmpdir.name) / "evidence.sqlite")
        seed_sample_corpus(self.rt)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_verify_and_record_persists_wal_and_audit(self) -> None:
        cred = SuiteCredential("OP-FILL-102", "STERILE_SUPERVISOR", "A_STERILE_FILL", 3)
        report = self.rt["evidence"].verify_and_record(
            ComplianceSessionInput(
                audit_id="AUD-E1",
                session_id="SESS-E1",
                turn_idx=1,
                utterance="批次 LOT-20260615A 湿热灭菌釜F0值低于15.0分钟能否重灭菌放行？",
                credential=cred,
                query_ts="2026-06-15T09:00:00Z",
                draft_claims=(
                    DraftClaim(1, "湿热灭菌釜F0值低于15.0分钟时严禁直接重灭菌放行，必须锁定该批次并由质量受权人QP启动CAPA调查。"),
                ),
            )
        )
        self.assertTrue(report.grounded_pass)
        self.assertGreater(report.wal_seq, 0)
        saved = self.rt["evidence"].get_audit("AUD-E1")
        self.assertIsNotNone(saved)
        self.assertTrue(saved["grounded_pass"])

    def test_replay_detects_drift_after_sop_retirement(self) -> None:
        cred = SuiteCredential("OP-FILL-102", "STERILE_SUPERVISOR", "A_STERILE_FILL", 3)
        self.rt["evidence"].verify_and_record(
            ComplianceSessionInput(
                audit_id="AUD-E2",
                session_id="SESS-E2",
                turn_idx=1,
                utterance="A级层流区与B级背景区正压差低于15Pa如何处理？",
                credential=cred,
                query_ts="2026-06-15T09:00:00Z",
                draft_claims=(
                    DraftClaim(1, "A级层流区与B级背景区正压差低于15Pa持续超过3分钟，立即中止灌装线并隔离受影响西林瓶。"),
                ),
            )
        )
        # Retire SOP-STER-201-v2
        self.rt["chain"].transition_revision(
            "SOP-STER-201-v2", expected_lock_seq=1, new_state="RETIRED", retired_at="2026-07-01T00:00:00Z"
        )
        diff = self.rt["evidence"].replay_audit("AUD-E2", replay_ts="2026-07-02T00:00:00Z")
        self.assertTrue(diff.original_pass)
        self.assertFalse(diff.replayed_pass)
        self.assertTrue(diff.drift_detected)
        self.assertTrue(any("RETIRED_SOP_CITED" in r for r in diff.newly_blocked_reasons))

    def test_multiturn_history_carried_in_evidence(self) -> None:
        cred = SuiteCredential("OP-FILL-102", "STERILE_SUPERVISOR", "A_STERILE_FILL", 3)
        t1 = TurnMemoryEntry(1, "批次 LOT-20260615A 在无菌灌装线 EQP-AC-04 出现 DEV-9921。")
        report = self.rt["evidence"].verify_and_record(
            ComplianceSessionInput(
                audit_id="AUD-E3",
                session_id="SESS-E3",
                turn_idx=2,
                utterance="该批次压差低于15Pa持续超过3分钟怎么处理？",
                credential=cred,
                query_ts="2026-06-15T09:05:00Z",
                history=(t1,),
                draft_claims=(
                    DraftClaim(1, "A级层流区与B级背景区正压差低于15Pa持续超过3分钟，立即中止灌装线并隔离受影响西林瓶。"),
                ),
            )
        )
        self.assertIn("LOT-20260615A", report.rewritten_query)
        self.assertTrue(report.grounded_pass)

    def test_cross_suite_violation_recorded_as_failed_audit(self) -> None:
        solid_cred = SuiteCredential("OP-SOL-309", "TABLETING", "C_SOLID_DOSE", 2)
        report = self.rt["evidence"].verify_and_record(
            ComplianceSessionInput(
                audit_id="AUD-E4",
                session_id="SESS-E4",
                turn_idx=1,
                utterance="A级无菌灌装线F0值低于15.0分钟能否放行？",
                credential=solid_cred,
                query_ts="2026-06-15T09:10:00Z",
                draft_claims=(
                    DraftClaim(1, "湿热灭菌釜F0值低于15.0分钟时严禁直接重灭菌放行，必须锁定该批次并由质量受权人QP启动CAPA调查。"),
                ),
            )
        )
        self.assertFalse(report.grounded_pass)
        saved = self.rt["evidence"].get_audit("AUD-E4")
        self.assertFalse(saved["grounded_pass"])
        self.assertGreaterEqual(saved["blocked_count"], 1)

    def test_recent_wal_events_ordered_descending(self) -> None:
        events = self.rt["evidence"].recent_wal_events(limit=10)
        self.assertGreater(len(events), 0)
        seqs = [e["event_seq"] for e in events]
        self.assertEqual(seqs, sorted(seqs, reverse=True))

    def test_replay_missing_audit_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.rt["evidence"].replay_audit("AUD-DOES-NOT-EXIST")


if __name__ == "__main__":
    unittest.main()
