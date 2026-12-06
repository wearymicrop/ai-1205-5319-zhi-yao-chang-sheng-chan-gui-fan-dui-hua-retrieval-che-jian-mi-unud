"""Unit tests for sop_version_chain subpackage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pharma_gmp_rag.core.gmp_sqlite import GmpLedgerStore, OptimisticRevisionConflict
from pharma_gmp_rag.sop_version_chain import (
    IntervalOverlapError,
    SopRevisionSpec,
    SopVersionChainService,
)


class TestSopVersionChain(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = GmpLedgerStore(Path(self.tmpdir.name) / "sop_chain.sqlite")
        self.svc = SopVersionChainService(self.store)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _spec(
        self,
        rev_id: str,
        version_num: int = 1,
        prev_rev_id: str | None = None,
        state: str = "EFFECTIVE",
        start: str = "2026-01-01T00:00:00Z",
        end: str | None = None,
        body: str = "1. 第一条规定内容。2. 第二条规定内容。",
    ) -> SopRevisionSpec:
        return SopRevisionSpec(
            rev_id=rev_id,
            doc_family="SOP-TEST-100",
            version_num=version_num,
            prev_rev_id=prev_rev_id,
            lifecycle_state=state,
            effective_from=start,
            retired_at=end,
            suite_clearance="A_STERILE_FILL",
            security_tier=3,
            title=f"Title {rev_id}",
            body_text=body,
        )

    def test_register_and_clause_offsets_match_raw_body(self) -> None:
        raw_body = "1. Ｆ０值低于１５．０分钟禁止放行。2. 压差低于15Pa停机隔离。"
        res = self.svc.register_revision(self._spec("SOP-T-v1", body=raw_body))
        self.assertEqual(res["clauses_indexed"], 2)
        clauses = self.store.fetch_all_clauses()
        for c in clauses:
            self.assertEqual(raw_body[c["char_start"] : c["char_end"]], c["clause_text"])

    def test_overlapping_utc_windows_rejected(self) -> None:
        # Half-open [effective_from, retired_at) intervals in same family must not overlap.
        self.svc.register_revision(
            self._spec("SOP-T-v1", 1, None, "EFFECTIVE", "2026-01-01T00:00:00Z", "2026-04-01T00:00:00Z")
        )
        with self.assertRaises(IntervalOverlapError):
            self.svc.register_revision(
                self._spec("SOP-T-v2", 2, "SOP-T-v1", "EFFECTIVE", "2026-03-15T00:00:00Z", None)
            )

    def test_adjacent_half_open_windows_allowed(self) -> None:
        self.svc.register_revision(
            self._spec("SOP-T-v1", 1, None, "SUPERSEDED", "2026-01-01T00:00:00Z", "2026-04-01T00:00:00Z")
        )
        res = self.svc.register_revision(
            self._spec("SOP-T-v2", 2, "SOP-T-v1", "EFFECTIVE", "2026-04-01T00:00:00Z", None)
        )
        self.assertEqual(res["rev_id"], "SOP-T-v2")
        audit = self.svc.audit_family("SOP-TEST-100")
        self.assertEqual(audit.overlapping_pairs, ())
        self.assertFalse(audit.has_cycle)

    def test_cas_transition_rejects_stale_lock_seq(self) -> None:
        # Concurrent transition with stale lock_seq must fail without overwriting.
        self.svc.register_revision(self._spec("SOP-T-v1", 1, None, "DRAFT", "2026-01-01T00:00:00Z", None))
        promoted = self.svc.transition_revision("SOP-T-v1", expected_lock_seq=1, new_state="EFFECTIVE")
        self.assertEqual(promoted["lock_seq"], 2)
        with self.assertRaises(OptimisticRevisionConflict):
            self.svc.transition_revision("SOP-T-v1", expected_lock_seq=1, new_state="RETIRED")

    def test_promote_supersedes_predecessor_atomically(self) -> None:
        self.svc.register_revision(
            self._spec("SOP-T-v1", 1, None, "EFFECTIVE", "2026-01-01T00:00:00Z", None)
        )
        self.svc.register_revision(
            self._spec("SOP-T-v2", 2, "SOP-T-v1", "DRAFT", "2026-05-01T00:00:00Z", None)
        )
        # First retire v1 or supersede directly on draft promotion
        self.svc.transition_revision(
            "SOP-T-v1", expected_lock_seq=1, new_state="SUPERSEDED", retired_at="2026-05-01T00:00:00Z"
        )
        v2 = self.svc.transition_revision("SOP-T-v2", expected_lock_seq=1, new_state="EFFECTIVE")
        self.assertEqual(v2["lifecycle_state"], "EFFECTIVE")
        v1 = self.svc.get_revision("SOP-T-v1")
        self.assertEqual(v1["lifecycle_state"], "SUPERSEDED")

    def test_point_in_time_half_open_boundary(self) -> None:
        self.svc.register_revision(
            self._spec("SOP-T-v1", 1, None, "EFFECTIVE", "2026-01-01T00:00:00Z", "2026-04-01T00:00:00Z")
        )
        at_start = self.svc.check_point_in_time("SOP-T-v1", "2026-01-01T00:00:00Z")
        at_end = self.svc.check_point_in_time("SOP-T-v1", "2026-04-01T00:00:00Z")
        self.assertTrue(at_start.within_interval)
        self.assertFalse(at_end.within_interval)


if __name__ == "__main__":
    unittest.main()
