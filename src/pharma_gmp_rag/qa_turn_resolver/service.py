"""Service facade for multi-turn GMP deviation dialogue resolution."""

from __future__ import annotations

from .contracts import ResolvedTurnQuery, TurnMemoryEntry
from .coref_rewriter import extract_gmp_entities, resolve_dialogue_turn, scan_unicode_spans, tokenize_folded_terms


class QaTurnResolverService:
    """Stateful-friendly service handling multi-turn QP inquiry parsing and coreference."""

    def resolve(
        self,
        session_id: str,
        turn_idx: int,
        utterance: str,
        history: list[TurnMemoryEntry] | None = None,
    ) -> ResolvedTurnQuery:
        return resolve_dialogue_turn(
            session_id=session_id,
            turn_idx=turn_idx,
            utterance=utterance,
            history=history or [],
        )

    def inspect_spans(self, raw_text: str) -> list[dict[str, object]]:
        return [
            {
                "raw_start": sp.raw_start,
                "raw_end": sp.raw_end,
                "raw_text": sp.raw_text,
                "folded_text": sp.folded_text,
                "kind": sp.kind,
                "slice_matches_raw": raw_text[sp.raw_start : sp.raw_end] == sp.raw_text,
            }
            for sp in scan_unicode_spans(raw_text)
        ]

    def extract_entities(self, text: str) -> dict[str, str]:
        return extract_gmp_entities(text)

    def tokenize(self, text: str) -> list[str]:
        return tokenize_folded_terms(text)
