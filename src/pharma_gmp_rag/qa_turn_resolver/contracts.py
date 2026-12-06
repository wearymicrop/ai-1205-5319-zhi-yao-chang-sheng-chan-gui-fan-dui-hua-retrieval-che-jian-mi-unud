"""Public contracts for multi-turn GMP QA dialogue resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TurnMemoryEntry:
    """Single historical dialogue turn supplied by a Qualified Person or operator."""

    turn_idx: int
    utterance: str
    suite_code: str = ""
    extracted_entities: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class UnicodeSpan:
    """Exact raw-text character span paired with its NFKC-folded normalized token."""

    raw_start: int
    raw_end: int
    raw_text: str
    folded_text: str
    kind: str


@dataclass(frozen=True)
class EntityAnchor:
    """Resolved GMP entity (lot, deviation, equipment, or SOP family) carried across turns."""

    slot_name: str
    value: str
    source_turn: int
    resolved_via_anaphora: bool = False


@dataclass(frozen=True)
class ResolvedTurnQuery:
    """Structured output after coreference resolution and span-safe Unicode folding."""

    session_id: str
    turn_idx: int
    raw_utterance: str
    rewritten_query: str
    spans: tuple[UnicodeSpan, ...]
    anchors: tuple[EntityAnchor, ...]
    query_terms: tuple[str, ...]
    anaphora_replacements: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_idx": self.turn_idx,
            "raw_utterance": self.raw_utterance,
            "rewritten_query": self.rewritten_query,
            "spans": [
                {
                    "raw_start": s.raw_start,
                    "raw_end": s.raw_end,
                    "raw_text": s.raw_text,
                    "folded_text": s.folded_text,
                    "kind": s.kind,
                }
                for s in self.spans
            ],
            "anchors": [
                {
                    "slot_name": a.slot_name,
                    "value": a.value,
                    "source_turn": a.source_turn,
                    "resolved_via_anaphora": a.resolved_via_anaphora,
                }
                for a in self.anchors
            ],
            "query_terms": list(self.query_terms),
            "anaphora_replacements": list(self.anaphora_replacements),
        }
