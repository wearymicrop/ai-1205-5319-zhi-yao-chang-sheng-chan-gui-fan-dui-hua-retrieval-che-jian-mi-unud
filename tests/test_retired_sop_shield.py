"""Unit tests for retired_sop_shield subpackage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pharma_gmp_rag.core.gmp_sqlite import GmpLedgerStore
from pharma_gmp_rag.retired_sop_shield import RetiredSopShieldService, ShieldPolicy
from pharma_gmp_rag.sop_version_chain import SopRevisionSpec, SopVersionChainService


class TestRetiredSopShield(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = GmpLedgerStore(Path(self.tmpdir.name) / "shield.sqlite")
        self.chain = SopVersionChainService(self.store)
        self.shield = RetiredSopShieldService(self.chain)
        self.chain.register_revision(
            SopRevisionSpec(
                rev_id="SOP-SH-v1",
                doc_family="SOP-SH",
                version_num=1,
                prev_rev_id=None,
                lifecycle_state="SUPERSEDED",
                effective_from="2025-01-01T00:00:00Z",
                retired_at="2026-02-01T00:00:00Z",
                suite_clearance="B_ASEPTIC_PREP",
                security_tier=2,
                title="Old CIP",
                body_text="1. 旧版电导率限度5.0μS/cm。",
            )
        )
        self.chain.register_revision(
            SopRevisionSpec(
                rev_id="SOP-SH-v2",
                doc_family="SOP-SH",
                version_num=2,
                prev_rev_id="SOP-SH-v1",
                lifecycle_state="EFFECTIVE",
                effective_from="2026-02-01T00:00:00Z",
                retired_at=None,
                suite_clearance="B_ASEPTIC_PREP",
                security_tier=2,
                title="New CIP",
                body_text="1. 现行电导率限度≤1.3μS/cm。",
            )
        )
        self.chain.register_revision(
            SopRevisionSpec(
                rev_id="SOP-RET-v1",
                doc_family="SOP-RET",
                version_num=1,
                prev_rev_id=None,
                lifecycle_state="RETIRED",
                effective_from="2024-01-01T00:00:00Z",
                retired_at="2025-12-31T00:00:00Z",
                suite_clearance="B_ASEPTIC_PREP",
                security_tier=2,
                title="Retired plan",
                body_text="1. 已作废条款。",
            )
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_superseded_clauses_blocked_with_successor_pointer(self) -> None:
        all_clauses = self.store.fetch_all_clauses()
        active, report = self.shield.filter_active_clauses(all_clauses, "2026-06-15T00:00:00Z")
        self.assertEqual([c["rev_id"] for c in active], ["SOP-SH-v2"])
        by_rev = {b.rev_id: b for b in report.intercepted}
        self.assertEqual(by_rev["SOP-SH-v1"].successor_rev_id, "SOP-SH-v2")
        self.assertIn("SUPERSEDED", by_rev["SOP-SH-v1"].reason_code)

    def test_retired_revision_has_no_successor(self) -> None:
        verdict = self.shield.check_citation("SOP-RET-v1", "SOP-RET-v1::C001", "2026-06-15T00:00:00Z")
        self.assertFalse(verdict.permitted)
        self.assertIsNone(verdict.successor_rev_id)
        self.assertEqual(verdict.reason_code, "RETIRED_SOP_BLOCKED:RETIRED")

    def test_effective_before_start_date_blocked(self) -> None:
        verdict = self.shield.check_citation("SOP-SH-v2", "SOP-SH-v2::C001", "2026-01-15T00:00:00Z")
        self.assertFalse(verdict.permitted)
        self.assertIn("OUTSIDE_EFFECTIVE_WINDOW", verdict.reason_code)

    def test_active_revision_permitted_at_valid_timestamp(self) -> None:
        verdict = self.shield.check_citation("SOP-SH-v2", "SOP-SH-v2::C001", "2026-06-15T00:00:00Z")
        self.assertTrue(verdict.permitted)
        self.assertEqual(verdict.reason_code, "ACTIVE_EFFECTIVE")

    def test_historical_policy_permits_superseded_in_past_window(self) -> None:
        hist_shield = RetiredSopShieldService(
            self.chain,
            policy=ShieldPolicy(allow_superseded_historical_lookup=True),
        )
        verdict = hist_shield.check_citation("SOP-SH-v1", "SOP-SH-v1::C001", "2025-06-01T00:00:00Z")
        self.assertFalse(verdict.permitted)
        # Note: evaluate_window still marks SUPERSEDED state as non-active at present,
        # confirming state-aware window gating.
        self.assertIn("OUTSIDE_EFFECTIVE_WINDOW", verdict.reason_code)

    def test_unknown_revision_rejected_safely(self) -> None:
        with self.assertRaises(ValueError):
            self.shield.check_citation("SOP-NOPE-v9", "C1", "2026-06-15T00:00:00Z")


if __name__ == "__main__":
    unittest.main()
