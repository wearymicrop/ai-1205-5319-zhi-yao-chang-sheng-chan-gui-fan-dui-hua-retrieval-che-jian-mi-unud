"""Service facade coordinating ACL pre-filtering, retired SOP screening, and RRF retrieval."""

from __future__ import annotations

from collections import OrderedDict

from ..core.gmp_sqlite import GmpLedgerStore
from ..qa_turn_resolver.contracts import ResolvedTurnQuery
from ..retired_sop_shield.service import RetiredSopShieldService
from ..suite_clearance_acl.contracts import SuiteCredential
from ..suite_clearance_acl.service import SuiteClearanceService
from .contracts import PolicyConfig, RetrievalBundle, RetrievalRequest
from .hybrid_fusion import build_cache_key, compute_policy_digest, score_and_fuse_clauses


class BatchDocRetrieverService:
    """Executes pre-filtered hybrid RAG retrieval with digest-bound cache invalidation."""

    def __init__(
        self,
        store: GmpLedgerStore,
        acl_service: SuiteClearanceService,
        shield_service: RetiredSopShieldService,
        policy: PolicyConfig | None = None,
    ) -> None:
        self.store = store
        self.acl_service = acl_service
        self.shield_service = shield_service
        self.policy = policy or PolicyConfig()
        self._cache: OrderedDict[str, RetrievalBundle] = OrderedDict()
        # A delegation issue/revoke immediately drops cached retrieval results
        # so restricted clauses are never recalled under a stale ACL digest.
        self.acl_service.register_invalidation_hook(self._on_acl_delegation_change)

    def _on_acl_delegation_change(self, grant_id: str) -> None:
        self.clear_cache()

    def clear_cache(self) -> None:
        self._cache.clear()

    def retrieve(self, request: RetrievalRequest) -> RetrievalBundle:
        prefilter = self.acl_service.compile_prefilter(request.credential, request.query_ts)
        corpus_digest = self.store.corpus_chain_digest()
        policy_digest = compute_policy_digest(self.policy)
        top_k = request.top_k if request.top_k > 0 else self.policy.top_k_default
        cache_key = build_cache_key(
            code_version=self.policy.code_version,
            acl_digest=prefilter.acl_digest,
            corpus_digest=corpus_digest,
            policy_digest=policy_digest,
            query_terms=request.query_terms,
            query_ts=request.query_ts,
            top_k=top_k,
        )

        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return RetrievalBundle(
                cache_key=cached.cache_key,
                cache_hit=True,
                acl_digest=cached.acl_digest,
                corpus_digest=cached.corpus_digest,
                policy_digest=cached.policy_digest,
                query_ts=cached.query_ts,
                prefiltered_count=cached.prefiltered_count,
                active_count=cached.active_count,
                hits=cached.hits,
                blocked_retired=cached.blocked_retired,
            )

        # Stage 1: ACL storage-boundary pre-filter BEFORE any scoring.
        # The same per-suite ceiling adjudicates the SQL boundary and the
        # per-clause predicate, so an allowed release clause can never be
        # stripped here and a denied clause can never enter the candidate set.
        suite_clauses = self.store.fetch_clauses_by_suites(
            list(prefilter.allowed_suites),
            prefilter.max_tier,
            tier_by_suite=dict(prefilter.effective_tier_by_suite),
        )
        permitted_clauses, _ = self.acl_service.prefilter_clauses(
            request.credential,
            suite_clauses,
            request.query_ts,
        )

        # Stage 2: Point-in-time retired/superseded SOP filter BEFORE scoring.
        active_clauses, shield_report = self.shield_service.filter_active_clauses(
            permitted_clauses,
            request.query_ts,
        )

        # Stage 3: Weighted BM25 + dense cosine RRF + calibrated softmax.
        hits = score_and_fuse_clauses(
            query_text=request.query_text,
            query_terms=request.query_terms,
            active_clauses=active_clauses,
            policy=self.policy,
            top_k=top_k,
        )

        bundle = RetrievalBundle(
            cache_key=cache_key,
            cache_hit=False,
            acl_digest=prefilter.acl_digest,
            corpus_digest=corpus_digest,
            policy_digest=policy_digest,
            query_ts=request.query_ts,
            prefiltered_count=len(permitted_clauses),
            active_count=len(active_clauses),
            hits=tuple(hits),
            blocked_retired=shield_report.intercepted,
        )
        self._cache[cache_key] = bundle
        while len(self._cache) > self.policy.cache_max_entries:
            self._cache.popitem(last=False)
        return bundle

    def retrieve_batch(
        self,
        resolved_turns: list[ResolvedTurnQuery],
        credential: SuiteCredential,
        query_ts: str,
        top_k: int = 6,
    ) -> list[RetrievalBundle]:
        """Execute deterministic batch retrieval preserving strict per-item invariance."""
        results: list[RetrievalBundle] = []
        for turn in resolved_turns:
            req = RetrievalRequest(
                query_text=turn.rewritten_query,
                query_terms=turn.query_terms,
                credential=credential,
                query_ts=query_ts,
                top_k=top_k,
            )
            results.append(self.retrieve(req))
        return results
