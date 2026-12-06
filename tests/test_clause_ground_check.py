"""Unit tests for clause_ground_check subpackage (sentence-level grounding & )."""

from __future__ import annotations

import unittest

from pharma_gmp_rag.batch_doc_retriever.contracts import RetrievalBundle, ScoredClauseHit
from pharma_gmp_rag.clause_ground_check import ClauseGroundCheckService, DraftClaim
from pharma_gmp_rag.retired_sop_shield.contracts import InterceptedCitation


class TestClauseGroundCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ClauseGroundCheckService(min_overlap=0.45, min_prob=0.10)
        self.raw_body = "1. 湿热灭菌釜F0值低于15.0分钟时严禁直接重灭菌放行。\n2. Ａ级层流区压差低于15Pa应立即停机。"
        c1 = "湿热灭菌釜F0值低于15.0分钟时严禁直接重灭菌放行。"
        c2 = "Ａ级层流区压差低于15Pa应立即停机。"
        s1 = self.raw_body.index(c1)
        s2 = self.raw_body.index(c2)
        self.bundle = RetrievalBundle(
            cache_key="k1",
            cache_hit=False,
            acl_digest="acl1",
            corpus_digest="corp1",
            policy_digest="pol1",
            query_ts="2026-06-15T00:00:00Z",
            prefiltered_count=2,
            active_count=2,
            hits=(
                ScoredClauseHit(
                    clause_id="SOP-STER-201-v2::C001",
                    rev_id="SOP-STER-201-v2",
                    doc_family="SOP-STER-201",
                    suite_clearance="A_STERILE_FILL",
                    security_tier=3,
                    char_start=s1,
                    char_end=s1 + len(c1),
                    clause_text=c1,
                    bm25_score=2.5,
                    dense_cosine=0.8,
                    rrf_score=0.016,
                    calibrated_prob=0.55,
                ),
                ScoredClauseHit(
                    clause_id="SOP-STER-201-v2::C002",
                    rev_id="SOP-STER-201-v2",
                    doc_family="SOP-STER-201",
                    suite_clearance="A_STERILE_FILL",
                    security_tier=3,
                    char_start=s2,
                    char_end=s2 + len(c2),
                    clause_text=c2,
                    bm25_score=2.1,
                    dense_cosine=0.75,
                    rrf_score=0.015,
                    calibrated_prob=0.45,
                ),
            ),
            blocked_retired=(
                InterceptedCitation(
                    rev_id="SOP-STER-201-v1",
                    doc_family="SOP-STER-201",
                    lifecycle_state="SUPERSEDED",
                    reason_code="RETIRED_SOP_BLOCKED:SUPERSEDED",
                    successor_rev_id="SOP-STER-201-v2",
                    query_ts="2026-06-15T00:00:00Z",
                ),
            ),
        )

    def test_valid_sentences_ground_with_exact_offsets(self) -> None:
        report = self.svc.verify_claims(
            claims=[
                DraftClaim(1, "湿热灭菌釜F0值低于15.0分钟时严禁直接重灭菌放行。"),
                DraftClaim(2, "A级层流区压差低于15Pa应立即停机。"),
            ],
            bundle=self.bundle,
            raw_body_by_rev={"SOP-STER-201-v2": self.raw_body},
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.grounded_count, 2)
        self.assertTrue(all(g.exact_offset_verified for g in report.grounded_sentences))

    def test_explicit_retired_citation_rejected(self) -> None:
        report = self.svc.verify_claims(
            claims=[DraftClaim(1, "允许直接重灭菌一次", cited_rev_id="SOP-STER-201-v1")],
            bundle=self.bundle,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.failures[0].reason_code, "RETIRED_SOP_CITED")

    def test_ungrounded_hallucination_rejected(self) -> None:
        report = self.svc.verify_claims(
            claims=[DraftClaim(1, "无需任何记录直接装箱出库销售给客户")],
            bundle=self.bundle,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.failures[0].reason_code, "UNGROUNDED_CLAIM")

    def test_disallowed_cross_suite_diagnostic(self) -> None:
        report = self.svc.verify_claims(
            claims=[DraftClaim(1, "固体制剂片重超出±5.0%时应触发停机剔废")],
            bundle=self.bundle,
            disallowed_clauses=[
                {
                    "rev_id": "SOP-SOL-1",
                    "suite_clearance": "C_SOLID_DOSE",
                    "lifecycle_state": "EFFECTIVE",
                    "clause_text": "固体制剂片重超出±5.0%时应触发停机剔废并核查冲模磨损。",
                }
            ],
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.failures[0].reason_code, "CROSS_SUITE_ACL_VIOLATION")

    def test_offset_mismatch_detected(self) -> None:
        # Corrupted raw body / offset mismatch must be flagged instead of silently passing.
        corrupted = {"SOP-STER-201-v2": "shifted prefix " + self.raw_body}
        report = self.svc.verify_claims(
            claims=[DraftClaim(1, "湿热灭菌釜F0值低于15.0分钟时严禁直接重灭菌放行。")],
            bundle=self.bundle,
            raw_body_by_rev=corrupted,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.failures[0].reason_code, "OFFSET_MISMATCH")

    def test_empty_claims_list_rejected(self) -> None:
        report = self.svc.verify_claims(claims=[], bundle=self.bundle)
        self.assertFalse(report.passed)
        self.assertEqual(report.failures[0].reason_code, "EMPTY_CLAIMS")


if __name__ == "__main__":
    unittest.main()
