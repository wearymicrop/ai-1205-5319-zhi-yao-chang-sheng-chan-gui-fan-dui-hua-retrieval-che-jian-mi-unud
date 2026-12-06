"""Service facade for sentence-level GMP clause citation verification."""

from __future__ import annotations

from ..batch_doc_retriever.contracts import RetrievalBundle
from .contracts import ComplianceCheckReport, DraftClaim
from .offset_verifier import check_claims_against_bundle


class ClauseGroundCheckService:
    """Verifies each draft compliance sentence against active retrieved GMP clauses."""

    def __init__(self, min_overlap: float = 0.42, min_prob: float = 0.05) -> None:
        self.min_overlap = float(min_overlap)
        self.min_prob = float(min_prob)

    def verify_claims(
        self,
        claims: list[DraftClaim],
        bundle: RetrievalBundle,
        raw_body_by_rev: dict[str, str] | None = None,
        disallowed_clauses: list[dict[str, object]] | None = None,
    ) -> ComplianceCheckReport:
        return check_claims_against_bundle(
            claims=claims,
            bundle=bundle,
            raw_body_by_rev=raw_body_by_rev,
            min_overlap=self.min_overlap,
            min_prob=self.min_prob,
            disallowed_clauses=disallowed_clauses,
        )
