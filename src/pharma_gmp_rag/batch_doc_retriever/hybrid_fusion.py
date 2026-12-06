"""Numerically stable RRF + BM25 + dense trigram cosine retrieval with digest-bound cache."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from typing import Any

from .contracts import PolicyConfig, ScoredClauseHit

DENSE_DIM = 48


def stable_logsumexp(logits: list[float]) -> float:
    """Max-shifted LogSumExp preventing overflow/underflow on extreme logits."""
    if not logits:
        raise ValueError("logits must be non-empty")
    max_val = max(logits)
    if math.isinf(max_val) or math.isnan(max_val):
        raise ValueError("logits contain non-finite value")
    shifted_sum = sum(math.exp(x - max_val) for x in logits)
    return max_val + math.log(shifted_sum)


def stable_softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable temperature-scaled softmax normalized to sum == 1.0."""
    if not logits:
        return []
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    scaled = [float(x) / temperature for x in logits]
    lse = stable_logsumexp(scaled)
    probs = [math.exp(x - lse) for x in scaled]
    total = sum(probs)
    return [p / total for p in probs]


def encode_dense_query(text: str, dim: int = DENSE_DIM) -> list[float]:
    """Project query into the exact same deterministic 48-dim trigram space as clauses."""
    folded = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()
    vec = [0.0] * dim
    if not folded:
        return vec
    padded = f"^{folded}$"
    for idx in range(max(1, len(padded) - 2)):
        trigram = padded[idx : idx + 3]
        digest = hashlib.blake2b(trigram.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute bounded cosine similarity over equal-length L2-normalized vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    val = dot / (na * nb)
    return max(-1.0, min(1.0, val))


def compute_policy_digest(policy: PolicyConfig) -> str:
    """Hash policy hyperparameters so any hyperparameter edit invalidates cache."""
    payload = {
        "code_version": policy.code_version,
        "rrf_k": policy.rrf_k,
        "dense_weight": policy.dense_weight,
        "lexical_weight": policy.lexical_weight,
        "bm25_k1": policy.bm25_k1,
        "bm25_b": policy.bm25_b,
        "softmax_temperature": policy.softmax_temperature,
        "top_k_default": policy.top_k_default,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]


def build_cache_key(
    code_version: str,
    acl_digest: str,
    corpus_digest: str,
    policy_digest: str,
    query_terms: tuple[str, ...],
    query_ts: str,
    top_k: int,
) -> str:
    """Build immutable SHA-256 cache key preventing stale ACL or retired SOP hits."""
    payload = {
        "code_version": code_version,
        "acl_digest": acl_digest,
        "corpus_digest": corpus_digest,
        "policy_digest": policy_digest,
        "query_terms": list(query_terms),
        "query_ts": query_ts,
        "top_k": int(top_k),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def score_and_fuse_clauses(
    query_text: str,
    query_terms: tuple[str, ...],
    active_clauses: list[dict[str, Any]],
    policy: PolicyConfig,
    top_k: int,
) -> list[ScoredClauseHit]:
    """Score pre-filtered active clauses using Okapi BM25 + dense cosine + weighted RRF."""
    if not active_clauses or top_k <= 0:
        return []

    # Sort deterministically by clause_id first to ensure permutation/order invariance.
    canonical_clauses = sorted(active_clauses, key=lambda c: str(c["clause_id"]))
    n_docs = len(canonical_clauses)
    doc_lengths = [max(1, sum(int(v) for v in c["sparse_tf"].values())) for c in canonical_clauses]
    avg_dl = sum(doc_lengths) / n_docs

    unique_q_terms = sorted(set(query_terms))
    df_map: dict[str, int] = {}
    for term in unique_q_terms:
        df_map[term] = sum(1 for c in canonical_clauses if int(c["sparse_tf"].get(term, 0)) > 0)

    q_vec = encode_dense_query(query_text)
    bm25_scores: dict[str, float] = {}
    dense_scores: dict[str, float] = {}

    for clause, dl in zip(canonical_clauses, doc_lengths):
        cid = str(clause["clause_id"])
        tf_dict = clause["sparse_tf"]
        bm25 = 0.0
        for term in unique_q_terms:
            tf = int(tf_dict.get(term, 0))
            if tf <= 0:
                continue
            df = df_map[term]
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + policy.bm25_k1 * (1.0 - policy.bm25_b + policy.bm25_b * (dl / avg_dl))
            bm25 += idf * ((tf * (policy.bm25_k1 + 1.0)) / denom)
        bm25_scores[cid] = round(bm25, 8)
        dense_scores[cid] = round(cosine_similarity(q_vec, list(clause["dense_vec"])), 8)

    # Deterministic modality rankings with clause_id tie-breaker.
    lex_order = sorted(canonical_clauses, key=lambda c: (-bm25_scores[str(c["clause_id"])], str(c["clause_id"])))
    dense_order = sorted(canonical_clauses, key=lambda c: (-dense_scores[str(c["clause_id"])], str(c["clause_id"])))

    lex_rank = {str(c["clause_id"]): idx + 1 for idx, c in enumerate(lex_order)}
    dense_rank = {str(c["clause_id"]): idx + 1 for idx, c in enumerate(dense_order)}

    rrf_scores: dict[str, float] = {}
    for c in canonical_clauses:
        cid = str(c["clause_id"])
        rrf_val = (
            policy.lexical_weight / (policy.rrf_k + lex_rank[cid])
            + policy.dense_weight / (policy.rrf_k + dense_rank[cid])
        )
        rrf_scores[cid] = round(rrf_val, 10)

    fused = sorted(canonical_clauses, key=lambda c: (-rrf_scores[str(c["clause_id"])], str(c["clause_id"])))
    top_slice = fused[:top_k]
    raw_logits = [rrf_scores[str(c["clause_id"])] * 100.0 for c in top_slice]
    probs = stable_softmax(raw_logits, temperature=policy.softmax_temperature)

    hits: list[ScoredClauseHit] = []
    for c, prob in zip(top_slice, probs):
        cid = str(c["clause_id"])
        hits.append(
            ScoredClauseHit(
                clause_id=cid,
                rev_id=str(c["rev_id"]),
                doc_family=str(c["doc_family"]),
                suite_clearance=str(c["suite_clearance"]),
                security_tier=int(c["security_tier"]),
                char_start=int(c["char_start"]),
                char_end=int(c["char_end"]),
                clause_text=str(c["clause_text"]),
                bm25_score=bm25_scores[cid],
                dense_cosine=dense_scores[cid],
                rrf_score=rrf_scores[cid],
                calibrated_prob=round(prob, 8),
            )
        )
    return hits
