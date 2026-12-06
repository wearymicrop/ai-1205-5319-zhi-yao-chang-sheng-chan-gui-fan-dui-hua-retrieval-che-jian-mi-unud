"""Unicode span-safe tokenizer and GMP multi-turn anaphora rewriter."""

from __future__ import annotations

import re
import unicodedata

from .contracts import EntityAnchor, ResolvedTurnQuery, TurnMemoryEntry, UnicodeSpan

_LOT_RE = re.compile(r"\bLOT[-_]?[A-Za-z0-9]{4,20}\b", re.IGNORECASE)
_DEV_RE = re.compile(r"\bDEV[-_]?[A-Za-z0-9]{2,16}\b", re.IGNORECASE)
_EQP_RE = re.compile(r"\bEQP[-_][A-Za-z0-9-]{2,20}\b", re.IGNORECASE)
_SOP_RE = re.compile(r"\bSOP[-_][A-Za-z]{2,10}[-_]\d{2,4}(?:[-_]v\d+)?\b", re.IGNORECASE)
_SUITE_HINT_RE = re.compile(r"(?:[ABCD]\s*级(?:无菌|层流|固体制剂|冷链)?(?:灌装线|配液罐|压片|库)?)", re.IGNORECASE)

_ANAPHORA_RULES: tuple[tuple[str, str, str], ...] = (
    ("该批次", "lot_id", "批次 "),
    ("本批次", "lot_id", "批次 "),
    ("上述批次", "lot_id", "批次 "),
    ("该偏差", "deviation_id", "偏差单 "),
    ("上述偏差", "deviation_id", "偏差单 "),
    ("该设备", "equipment_id", "设备 "),
    ("同前设备", "equipment_id", "设备 "),
    ("该规范", "sop_family", "规范 "),
    ("上述SOP", "sop_family", "规范 "),
    ("该车间", "suite_hint", ""),
)


def _char_category(ch: str) -> str:
    if unicodedata.category(ch).startswith("M"):
        return "COMBINING"
    folded = unicodedata.normalize("NFKC", ch)
    if folded.isascii() and (folded.isalnum() or folded in {".", "-", "_", "%", "±"}):
        return "TECH"
    if "\u4e00" <= ch <= "\u9fff":
        return "CJK"
    if ch.isspace():
        return "SPACE"
    return "PUNCT"


def scan_unicode_spans(raw_text: str) -> list[UnicodeSpan]:
    """Scan raw text into exact [raw_start, raw_end) spans before NFKC folding."""
    spans: list[UnicodeSpan] = []
    n = len(raw_text)
    idx = 0
    while idx < n:
        ch = raw_text[idx]
        cat = _char_category(ch)
        if cat in {"SPACE", "PUNCT"}:
            idx += 1
            continue
        start = idx
        if cat == "TECH":
            idx += 1
            while idx < n:
                nxt_cat = _char_category(raw_text[idx])
                if nxt_cat in {"TECH", "COMBINING"}:
                    idx += 1
                else:
                    break
            raw_slice = raw_text[start:idx]
            folded = unicodedata.normalize("NFKC", raw_slice).lower().strip(".")
            if folded:
                spans.append(UnicodeSpan(start, idx, raw_slice, folded, "TECH"))
        elif cat == "CJK":
            idx += 1
            while idx < n and _char_category(raw_text[idx]) == "CJK":
                idx += 1
            raw_slice = raw_text[start:idx]
            folded = unicodedata.normalize("NFKC", raw_slice)
            spans.append(UnicodeSpan(start, idx, raw_slice, folded, "CJK"))
        else:
            idx += 1
    return spans


def extract_gmp_entities(raw_text: str) -> dict[str, str]:
    """Extract canonical GMP slot anchors from a single turn utterance."""
    normalized = unicodedata.normalize("NFKC", raw_text)
    entities: dict[str, str] = {}
    if m := _LOT_RE.search(normalized):
        entities["lot_id"] = m.group(0).upper()
    if m := _DEV_RE.search(normalized):
        entities["deviation_id"] = m.group(0).upper()
    if m := _EQP_RE.search(normalized):
        entities["equipment_id"] = m.group(0).upper()
    if m := _SOP_RE.search(normalized):
        entities["sop_family"] = m.group(0).upper()
    if m := _SUITE_HINT_RE.search(normalized):
        entities["suite_hint"] = re.sub(r"\s+", "", m.group(0))
    return entities


def tokenize_folded_terms(raw_text: str) -> list[str]:
    """Produce deterministic retrieval tokens (tech atoms + CJK 2-grams/3-grams) from spans."""
    spans = scan_unicode_spans(raw_text)
    terms: list[str] = []
    seen: set[str] = set()
    for sp in spans:
        if sp.kind == "TECH":
            for piece in re.split(r"[-_/]+", sp.folded_text):
                if len(piece) >= 2 and piece not in seen:
                    seen.add(piece)
                    terms.append(piece)
            if sp.folded_text not in seen:
                seen.add(sp.folded_text)
                terms.append(sp.folded_text)
        elif sp.kind == "CJK":
            run = sp.folded_text
            if len(run) <= 2:
                if run not in seen:
                    seen.add(run)
                    terms.append(run)
            else:
                for width in (2, 3):
                    for pos in range(0, len(run) - width + 1):
                        gram = run[pos : pos + width]
                        if gram not in seen:
                            seen.add(gram)
                            terms.append(gram)
    return terms


def resolve_dialogue_turn(
    session_id: str,
    turn_idx: int,
    utterance: str,
    history: list[TurnMemoryEntry],
) -> ResolvedTurnQuery:
    """Resolve multi-turn GMP references and normalize query without corrupting raw offsets."""
    if not utterance or not utterance.strip():
        raise ValueError("utterance must be non-empty")
    prior_slots: dict[str, tuple[str, int]] = {}
    for entry in sorted(history, key=lambda e: e.turn_idx):
        merged = dict(extract_gmp_entities(entry.utterance))
        merged.update(entry.extracted_entities)
        for slot, val in merged.items():
            if val:
                prior_slots[slot] = (val, entry.turn_idx)

    current_entities = extract_gmp_entities(utterance)
    rewritten = unicodedata.normalize("NFKC", utterance).strip()
    replacements: list[str] = []
    anchors: list[EntityAnchor] = []
    covered_slots: set[str] = set()

    for slot, val in sorted(current_entities.items()):
        anchors.append(EntityAnchor(slot_name=slot, value=val, source_turn=turn_idx, resolved_via_anaphora=False))
        covered_slots.add(slot)

    for pronoun, slot_name, prefix in _ANAPHORA_RULES:
        if pronoun in rewritten and slot_name in prior_slots:
            val, src_turn = prior_slots[slot_name]
            rewritten = rewritten.replace(pronoun, f"{prefix}{val}")
            replacements.append(f"{pronoun}->{val}")
            if slot_name not in covered_slots:
                anchors.append(
                    EntityAnchor(slot_name=slot_name, value=val, source_turn=src_turn, resolved_via_anaphora=True)
                )
                covered_slots.add(slot_name)

    for slot_name, (val, src_turn) in sorted(prior_slots.items()):
        if slot_name not in covered_slots:
            anchors.append(
                EntityAnchor(slot_name=slot_name, value=val, source_turn=src_turn, resolved_via_anaphora=True)
            )
            rewritten = f"{rewritten} [{slot_name}:{val}]"

    raw_spans = tuple(scan_unicode_spans(utterance))
    query_terms = tuple(tokenize_folded_terms(rewritten))
    return ResolvedTurnQuery(
        session_id=session_id,
        turn_idx=turn_idx,
        raw_utterance=utterance,
        rewritten_query=rewritten,
        spans=raw_spans,
        anchors=tuple(anchors),
        query_terms=query_terms,
        anaphora_replacements=tuple(replacements),
    )
