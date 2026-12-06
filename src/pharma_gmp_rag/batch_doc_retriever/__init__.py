"""Pre-filtered hybrid dense/lexical RRF clause retrieval subpackage."""

from .contracts import (
    PolicyConfig,
    RetrievalBundle,
    RetrievalRequest,
    ScoredClauseHit,
)
from .service import BatchDocRetrieverService

__all__ = [
    "PolicyConfig",
    "RetrievalBundle",
    "RetrievalRequest",
    "ScoredClauseHit",
    "BatchDocRetrieverService",
]
