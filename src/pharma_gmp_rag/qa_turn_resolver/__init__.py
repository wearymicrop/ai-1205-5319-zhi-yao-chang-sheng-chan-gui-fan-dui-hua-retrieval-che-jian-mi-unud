"""Multi-turn GMP deviation dialogue resolver subpackage."""

from .contracts import EntityAnchor, ResolvedTurnQuery, TurnMemoryEntry, UnicodeSpan
from .service import QaTurnResolverService

__all__ = [
    "EntityAnchor",
    "ResolvedTurnQuery",
    "TurnMemoryEntry",
    "UnicodeSpan",
    "QaTurnResolverService",
]
