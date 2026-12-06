"""Sentence-level offset verification and ungrounded/retired claim rejection."""

from __future__ import annotations

import re
import unicodedata

from ..batch_doc_retriever.contracts import RetrievalBundle, ScoredClauseHit
from .contracts import (
    ComplianceCheckReport,
    DraftClaim,
    GroundedSentence,
    VerificationFailure,
)


def _norm_tokens(text: str) -> set[str]:
    """Extract normalized CJK 2-grams and alphanumeric tokens for entailment overlap."""
    folded = unicodedata.normalize("NFKC", text).lower()
    tokens: set[str] = set()
    for tok in re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", folded):
        tokens.add(tok)
    for run in re.findall(r"[\u4e00-\u9fff]+", folded):
        if len(run) <= 2:
            tokens.add(run)
        else:
            for idx in range(len(run) - 1):
                tokens.add(run[idx : idx + 2])
    return tokens


def _overlap_score(claim: str, clause_text: str) -> float:
    """Compute directional token recall of claim tokens covered by active clause."""
    c_toks = _norm_tokens(claim)
    if not c_toks:
        return 0.0
    ref_toks = _norm_tokens(clause_text)
    if not ref_toks:
        return 0.0
    covered = len(c_toks & ref_toks)
    return round(covered / len(c_toks), 6)


def verify_raw_offset(
    raw_body_by_rev: dict[str, str],
    hit: ScoredClauseHit,
) -> bool:
    """Verify exact raw Unicode slice matches stored clause text without NFKC index drift."""
    raw_body = raw_body_by_rev.get(hit.rev_id)
    if raw_body is None:
        return True
    if hit.char_start < 0 or hit.char_end > len(raw_body) or hit.char_start >= hit.char_end:
        return False
    return raw_body[hit.char_start : hit.char_end] == hit.clause_text


def check_claims_against_bundle(
    claims: list[DraftClaim],
    bundle: RetrievalBundle,
    raw_body_by_rev: dict[str, str] | None = None,
    min_overlap: float = 0.42,
    min_prob: float = 0.05,
    disallowed_clauses: list[dict[str, object]] | None = None,
) -> ComplianceCheckReport:
    """Verify each sentence claim against active retrieved hits and flag leaked/retired citations."""
    if not claims:
        return ComplianceCheckReport(
            passed=False,
            total_sentences=0,
            grounded_count=0,
            rejected_count=1,
            failures=(
                VerificationFailure(
                    sentence_idx=0,
                    claim_text="",
                    reason_code="EMPTY_CLAIMS",
                    detail="No draft compliance claims supplied for verification.",
                ),
            ),
        )

    bodies = raw_body_by_rev or {}
    blocked_rev_ids = {b.rev_id for b in bundle.blocked_retired}
    grounded: list[GroundedSentence] = []
    failures: list[VerificationFailure] = []

    for claim in claims:
        if claim.cited_rev_id and claim.cited_rev_id in blocked_rev_ids:
            failures.append(
                VerificationFailure(
                    sentence_idx=claim.sentence_idx,
                    claim_text=claim.claim_text,
                    reason_code="RETIRED_SOP_CITED",
                    detail=f"Claim cites retired or superseded revision {claim.cited_rev_id}.",
                )
            )
            continue

        best_hit: ScoredClauseHit | None = None
        best_overlap = -1.0
        for hit in bundle.hits:
            if claim.cited_rev_id and hit.rev_id != claim.cited_rev_id:
                continue
            ov = _overlap_score(claim.claim_text, hit.clause_text)
            if ov > best_overlap:
                best_overlap = ov
                best_hit = hit

        if best_hit is not None and best_overlap >= min_overlap and best_hit.calibrated_prob >= min_prob:
            offset_ok = verify_raw_offset(bodies, best_hit)
            if not offset_ok:
                failures.append(
                    VerificationFailure(
                        sentence_idx=claim.sentence_idx,
                        claim_text=claim.claim_text,
                        reason_code="OFFSET_MISMATCH",
                        detail=f"Raw Unicode offset [{best_hit.char_start}:{best_hit.char_end}] mismatch on {best_hit.clause_id}.",
                    )
                )
            else:
                grounded.append(
                    GroundedSentence(
                        sentence_idx=claim.sentence_idx,
                        claim_text=claim.claim_text,
                        clause_id=best_hit.clause_id,
                        rev_id=best_hit.rev_id,
                        char_start=best_hit.char_start,
                        char_end=best_hit.char_end,
                        overlap_ratio=best_overlap,
                        calibrated_prob=best_hit.calibrated_prob,
                        exact_offset_verified=True,
                    )
                )
            continue

        # Diagnose why the claim failed: retired SOP match, cross-suite ACL match, or pure hallucination.
        reason_code = "UNGROUNDED_CLAIM"
        detail = f"Max active clause overlap {max(0.0, best_overlap):.3f} below threshold {min_overlap}."
        if disallowed_clauses:
            best_disallowed_ov = 0.0
            best_disallowed_row: dict[str, object] | None = None
            for row in disallowed_clauses:
                ov = _overlap_score(claim.claim_text, str(row.get("clause_text", "")))
                if ov > best_disallowed_ov:
                    best_disallowed_ov = ov
                    best_disallowed_row = row
            if best_disallowed_row is not None and best_disallowed_ov >= min_overlap:
                state = str(best_disallowed_row.get("lifecycle_state", ""))
                rev_id = str(best_disallowed_row.get("rev_id", ""))
                suite = str(best_disallowed_row.get("suite_clearance", ""))
                if state in {"RETIRED", "SUPERSEDED", "DRAFT"}:
                    reason_code = "RETIRED_SOP_CITED"
                    detail = f"Claim matches {state} revision {rev_id} (overlap={best_disallowed_ov:.3f})."
                else:
                    reason_code = "CROSS_SUITE_ACL_VIOLATION"
                    detail = f"Claim matches unauthorized suite {suite} revision {rev_id} (overlap={best_disallowed_ov:.3f})."

        failures.append(
            VerificationFailure(
                sentence_idx=claim.sentence_idx,
                claim_text=claim.claim_text,
                reason_code=reason_code,
                detail=detail,
            )
        )

    return ComplianceCheckReport(
        passed=len(failures) == 0 and len(grounded) == len(claims),
        total_sentences=len(claims),
        grounded_count=len(grounded),
        rejected_count=len(failures),
        grounded_sentences=tuple(grounded),
        failures=tuple(failures),
    )
