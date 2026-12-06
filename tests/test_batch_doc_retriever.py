"""Unit tests for batch_doc_retriever subpackage."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from pharma_gmp_rag.batch_doc_retriever import (
    BatchDocRetrieverService,
    PolicyConfig,
    RetrievalRequest,
)
from pharma_gmp_rag.batch_doc_retriever.hybrid_fusion import (
    score_and_fuse_clauses,
    stable_logsumexp,
    stable_softmax,
)
from pharma_gmp_rag.core.gmp_sqlite import GmpLedgerStore
from pharma_gmp_rag.qa_turn_resolver import QaTurnResolverService
from pharma_gmp_rag.retired_sop_shield import RetiredSopShieldService
from pharma_gmp_rag.sop_version_chain import SopRevisionSpec, SopVersionChainService
from pharma_gmp_rag.suite_clearance_acl import SuiteClearanceService, SuiteCredential


class TestBatchDocRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = GmpLedgerStore(Path(self.tmpdir.name) / "retriever.sqlite")
        self.turn = QaTurnResolverService()
        self.acl = SuiteClearanceService()
        self.chain = SopVersionChainService(self.store)
        self.shield = RetiredSopShieldService(self.chain)
        self.retriever = BatchDocRetrieverService(self.store, self.acl, self.shield)

        self.chain.register_revision(
            SopRevisionSpec(
                rev_id="SOP-STER-1",
                doc_family="SOP-STER",
                version_num=1,
                prev_rev_id=None,
                lifecycle_state="EFFECTIVE",
                effective_from="2026-01-01T00:00:00Z",
                retired_at=None,
                suite_clearance="A_STERILE_FILL",
                security_tier=3,
                title="Sterile F0",
                body_text="1. 湿热灭菌釜F0值低于15.0分钟严禁重灭菌放行。",
            )
        )
        self.chain.register_revision(
            SopRevisionSpec(
                rev_id="SOP-SOL-1",
                doc_family="SOP-SOL",
                version_num=1,
                prev_rev_id=None,
                lifecycle_state="EFFECTIVE",
                effective_from="2026-01-01T00:00:00Z",
                retired_at=None,
                suite_clearance="C_SOLID_DOSE",
                security_tier=2,
                title="Solid Tableting",
                body_text="1. 固体制剂片重超出±5.0%须停机剔废并核查冲模。",
            )
        )
        self.chain.register_revision(
            SopRevisionSpec(
                rev_id="SOP-SOL-OLD",
                doc_family="SOP-SOL-HIST",
                version_num=1,
                prev_rev_id=None,
                lifecycle_state="RETIRED",
                effective_from="2024-01-01T00:00:00Z",
                retired_at="2025-12-31T00:00:00Z",
                suite_clearance="C_SOLID_DOSE",
                security_tier=2,
                title="Solid Old",
                body_text="1. 固体制剂片重超出±10.0%才停机。",
            )
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_extreme_logits_logsumexp_and_softmax_precision(self) -> None:
        # Extreme logits ±500 must not overflow to inf/nan and must sum to 1.0.
        logits = [500.0, 499.0, -500.0]
        lse = stable_logsumexp(logits)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 500.0 + math.log(1.0 + math.exp(-1.0)), places=6)
        probs = stable_softmax(logits, temperature=1.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertTrue(all(math.isfinite(p) for p in probs))

    def test_acl_prefilter_prevents_leakage_and_starvation(self) -> None:
        # Query matches sterile text heavily, but solid-dose operator must only see C_SOLID_DOSE.
        cred = SuiteCredential("OP-SOL", "LEAD", "C_SOLID_DOSE", max_tier=2)
        resolved = self.turn.resolve("S1", 1, "湿热灭菌釜F0值低于15.0分钟与片重±5.0%")
        bundle = self.retriever.retrieve(
            RetrievalRequest(
                query_text=resolved.rewritten_query,
                query_terms=resolved.query_terms,
                credential=cred,
                query_ts="2026-06-15T00:00:00Z",
                top_k=1,
            )
        )
        self.assertEqual(len(bundle.hits), 1)
        self.assertEqual(bundle.hits[0].suite_clearance, "C_SOLID_DOSE")
        self.assertEqual(bundle.hits[0].rev_id, "SOP-SOL-1")

    def test_hybrid_rrf_fuses_dense_and_lexical_deterministically(self) -> None:
        # RRF prevents raw BM25 scale from drowning dense cosine similarity.
        clauses = self.store.fetch_all_clauses()
        active = [c for c in clauses if c["lifecycle_state"] == "EFFECTIVE"]
        resolved = self.turn.resolve("S1", 1, "固体制剂片重停机剔废")
        hits = score_and_fuse_clauses(
            resolved.rewritten_query,
            resolved.query_terms,
            active,
            PolicyConfig(),
            top_k=2,
        )
        self.assertEqual(hits[0].rev_id, "SOP-SOL-1")
        self.assertGreater(hits[0].rrf_score, hits[1].rrf_score)
        self.assertAlmostEqual(sum(h.calibrated_prob for h in hits), 1.0, places=6)

    def test_batch_and_permutation_invariance(self) -> None:
        # Reversed clause input order and batch vs single retrieval yield identical results.
        clauses = [c for c in self.store.fetch_all_clauses() if c["lifecycle_state"] == "EFFECTIVE"]
        resolved = self.turn.resolve("S1", 1, "湿热灭菌釜F0值")
        fwd = score_and_fuse_clauses(resolved.rewritten_query, resolved.query_terms, clauses, PolicyConfig(), 2)
        rev = score_and_fuse_clauses(
            resolved.rewritten_query, resolved.query_terms, list(reversed(clauses)), PolicyConfig(), 2
        )
        self.assertEqual([h.clause_id for h in fwd], [h.clause_id for h in rev])
        for a, b in zip(fwd, rev):
            self.assertAlmostEqual(a.calibrated_prob, b.calibrated_prob, places=7)

        cred = SuiteCredential("OP-QP", "QP", "QA_RELEASE_GLOBAL", max_tier=4)
        t2 = self.turn.resolve("S1", 2, "片重超出±5.0%")
        single = self.retriever.retrieve(
            RetrievalRequest(resolved.rewritten_query, resolved.query_terms, cred, "2026-06-15T00:00:00Z", 2)
        )
        batch = self.retriever.retrieve_batch([resolved, t2], cred, "2026-06-15T00:00:00Z", top_k=2)
        self.assertEqual([h.clause_id for h in single.hits], [h.clause_id for h in batch[0].hits])

    def test_cache_invalidated_on_sop_retirement_and_policy_change(self) -> None:
        # Promoting/retiring an SOP or changing policy updates corpus_digest/policy_digest and busts cache.
        cred = SuiteCredential("OP-QP", "QP", "QA_RELEASE_GLOBAL", max_tier=4)
        resolved = self.turn.resolve("S1", 1, "湿热灭菌釜F0值")
        req = RetrievalRequest(resolved.rewritten_query, resolved.query_terms, cred, "2026-06-15T00:00:00Z", 3)
        b1 = self.retriever.retrieve(req)
        b2 = self.retriever.retrieve(req)
        self.assertFalse(b1.cache_hit)
        self.assertTrue(b2.cache_hit)

        self.chain.transition_revision("SOP-STER-1", expected_lock_seq=1, new_state="RETIRED", retired_at="2026-06-01T00:00:00Z")
        b3 = self.retriever.retrieve(req)
        self.assertFalse(b3.cache_hit)
        self.assertNotEqual(b1.corpus_digest, b3.corpus_digest)
        self.assertTrue(all(h.rev_id != "SOP-STER-1" for h in b3.hits))

        other_retriever = BatchDocRetrieverService(
            self.store, self.acl, self.shield, policy=PolicyConfig(rrf_k=30)
        )
        b4 = other_retriever.retrieve(req)
        self.assertNotEqual(b3.policy_digest, b4.policy_digest)

    def test_retired_clause_is_recorded_in_blocked_notices(self) -> None:
        cred = SuiteCredential("OP-SOL", "LEAD", "C_SOLID_DOSE", max_tier=2)
        resolved = self.turn.resolve("S1", 1, "固体制剂片重")
        bundle = self.retriever.retrieve(
            RetrievalRequest(resolved.rewritten_query, resolved.query_terms, cred, "2026-06-15T00:00:00Z", 3)
        )
        blocked_ids = {b.rev_id for b in bundle.blocked_retired}
        self.assertIn("SOP-SOL-OLD", blocked_ids)


if __name__ == "__main__":
    unittest.main()
