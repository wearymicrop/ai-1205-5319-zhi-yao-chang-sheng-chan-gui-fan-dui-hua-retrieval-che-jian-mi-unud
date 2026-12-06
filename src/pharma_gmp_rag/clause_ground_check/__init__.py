"""Sentence-level clause citation grounding and compliance check subpackage."""

from .contracts import (
    ComplianceCheckReport,
    DraftClaim,
    GroundedSentence,
    VerificationFailure,
)
from .service import ClauseGroundCheckService

__all__ = [
    "ComplianceCheckReport",
    "DraftClaim",
    "GroundedSentence",
    "VerificationFailure",
    "ClauseGroundCheckService",
]
