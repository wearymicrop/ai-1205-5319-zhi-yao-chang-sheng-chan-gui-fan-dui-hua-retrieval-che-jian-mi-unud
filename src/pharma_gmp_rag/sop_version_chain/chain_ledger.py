"""SOP linked-chain interval validation, CAS lifecycle state, and clause offset indexing."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from datetime import datetime, timezone

from .contracts import (
    ActiveWindowCheck,
    ChainAuditReport,
    ClauseDraft,
    IntervalOverlapError,
    SopRevisionSpec,
    SupersessionLink,
)

DENSE_DIM = 48
_SENTENCE_BREAKS = {"。", "！", "？", "\n"}
_LEADING_INDEX_RE = re.compile(r"^\s*\d+\.\s*")


def parse_utc(ts: str) -> datetime:
    """Parse ISO-8601 UTC timestamp string into aware UTC datetime."""
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def intervals_overlap(
    start_a: str,
    end_a: str | None,
    start_b: str,
    end_b: str | None,
) -> bool:
    """Check whether two half-open UTC intervals [start, end) intersect."""
    sa = parse_utc(start_a)
    sb = parse_utc(start_b)
    ea = parse_utc(end_a) if end_a else datetime.max.replace(tzinfo=timezone.utc)
    eb = parse_utc(end_b) if end_b else datetime.max.replace(tzinfo=timezone.utc)
    if ea <= sa or eb <= sb:
        return True
    return sa < eb and sb < ea


def is_timestamp_in_interval(query_ts: str, effective_from: str, retired_at: str | None) -> bool:
    """Evaluate half-open point-in-time membership: effective_from <= query_ts < retired_at."""
    q = parse_utc(query_ts)
    start = parse_utc(effective_from)
    if q < start:
        return False
    if retired_at:
        end = parse_utc(retired_at)
        return q < end
    return True


def _clause_sparse_tf(clause_text: str) -> dict[str, int]:
    """Build deterministic sparse token frequencies over NFKC-folded CJK n-grams & tech tokens."""
    folded = unicodedata.normalize("NFKC", clause_text).lower()
    counts: dict[str, int] = {}
    for tok in re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", folded):
        counts[tok] = counts.get(tok, 0) + 1
        for piece in re.split(r"[-_/]+", tok):
            if len(piece) >= 2 and piece != tok:
                counts[piece] = counts.get(piece, 0) + 1
    for run in re.findall(r"[\u4e00-\u9fff]+", folded):
        if len(run) <= 2:
            counts[run] = counts.get(run, 0) + 1
        else:
            for width in (2, 3):
                for idx in range(0, len(run) - width + 1):
                    gram = run[idx : idx + width]
                    counts[gram] = counts.get(gram, 0) + 1
    return counts


def _clause_dense_vector(clause_text: str, dim: int = DENSE_DIM) -> tuple[float, ...]:
    """Deterministic L2-normalized signed character-trigram embedding vector."""
    folded = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", clause_text).lower()).strip()
    vec = [0.0] * dim
    if not folded:
        return tuple(vec)
    padded = f"^{folded}$"
    for idx in range(max(1, len(padded) - 2)):
        trigram = padded[idx : idx + 3]
        digest = hashlib.blake2b(trigram.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [round(v / norm, 8) for v in vec]
    return tuple(vec)


def split_clauses_with_offsets(rev_id: str, body_text: str) -> list[ClauseDraft]:
    """Split SOP body text into sentence clauses while preserving exact raw offsets."""
    clauses: list[ClauseDraft] = []
    n = len(body_text)
    cursor = 0
    seq = 1
    while cursor < n:
        while cursor < n and body_text[cursor].isspace():
            cursor += 1
        if cursor >= n:
            break
        end = cursor
        while end < n and body_text[end] not in _SENTENCE_BREAKS:
            end += 1
        if end < n and body_text[end] in _SENTENCE_BREAKS:
            end += 1
        raw_segment = body_text[cursor:end]
        m = _LEADING_INDEX_RE.match(raw_segment)
        adj_start = cursor + (m.end() if m else 0)
        adj_end = end
        while adj_end > adj_start and body_text[adj_end - 1].isspace():
            adj_end -= 1
        clause_str = body_text[adj_start:adj_end]
        if clause_str:
            clauses.append(
                ClauseDraft(
                    clause_id=f"{rev_id}::C{seq:03d}",
                    rev_id=rev_id,
                    seq_no=seq,
                    char_start=adj_start,
                    char_end=adj_end,
                    clause_text=clause_str,
                    sparse_tf=_clause_sparse_tf(clause_str),
                    dense_vec=_clause_dense_vector(clause_str),
                )
            )
            seq += 1
        cursor = end
    return clauses


def detect_chain_issues(doc_family: str, rows: list[dict[str, object]]) -> ChainAuditReport:
    """Validate supersession linked list for cycles and overlapping active UTC intervals."""
    by_id = {str(r["rev_id"]): r for r in rows}
    has_cycle = False
    for rev_id in by_id:
        seen: set[str] = set()
        curr: str | None = rev_id
        while curr:
            if curr in seen:
                has_cycle = True
                break
            seen.add(curr)
            parent = by_id.get(curr, {}).get("prev_rev_id")
            curr = str(parent) if parent else None
        if has_cycle:
            break

    overlaps: list[tuple[str, str]] = []
    ordered = sorted(rows, key=lambda r: (int(r["version_num"]), str(r["rev_id"])))
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            ra, rb = ordered[i], ordered[j]
            if ra["lifecycle_state"] == "DRAFT" or rb["lifecycle_state"] == "DRAFT":
                continue
            if intervals_overlap(
                str(ra["effective_from"]),
                str(ra["retired_at"]) if ra["retired_at"] else None,
                str(rb["effective_from"]),
                str(rb["retired_at"]) if rb["retired_at"] else None,
            ):
                overlaps.append((str(ra["rev_id"]), str(rb["rev_id"])))

    links = tuple(
        SupersessionLink(
            rev_id=str(r["rev_id"]),
            prev_rev_id=str(r["prev_rev_id"]) if r["prev_rev_id"] else None,
            version_num=int(r["version_num"]),
            lifecycle_state=str(r["lifecycle_state"]),
            effective_from=str(r["effective_from"]),
            retired_at=str(r["retired_at"]) if r["retired_at"] else None,
        )
        for r in ordered
    )
    active_ids = tuple(str(r["rev_id"]) for r in ordered if r["lifecycle_state"] == "EFFECTIVE")
    return ChainAuditReport(
        doc_family=doc_family,
        revision_count=len(ordered),
        active_rev_ids=active_ids,
        has_cycle=has_cycle,
        overlapping_pairs=tuple(overlaps),
        ordered_links=links,
    )


def validate_new_revision_window(spec: SopRevisionSpec, existing_rows: list[dict[str, object]]) -> None:
    """Enforce non-overlapping half-open UTC intervals for active/historical revisions."""
    start_dt = parse_utc(spec.effective_from)
    if spec.retired_at is not None and parse_utc(spec.retired_at) <= start_dt:
        raise IntervalOverlapError(f"Invalid interval on {spec.rev_id}: retired_at <= effective_from")
    if spec.lifecycle_state == "DRAFT":
        return
    for row in existing_rows:
        if row["lifecycle_state"] == "DRAFT":
            continue
        if intervals_overlap(
            spec.effective_from,
            spec.retired_at,
            str(row["effective_from"]),
            str(row["retired_at"]) if row["retired_at"] else None,
        ):
            raise IntervalOverlapError(
                f"UTC interval overlap in {spec.doc_family}: {spec.rev_id} overlaps {row['rev_id']}"
            )


def evaluate_window(row: dict[str, object], query_ts: str) -> ActiveWindowCheck:
    """Evaluate whether a revision is valid at query_ts."""
    state = str(row["lifecycle_state"])
    within = is_timestamp_in_interval(
        query_ts,
        str(row["effective_from"]),
        str(row["retired_at"]) if row["retired_at"] else None,
    )
    if state in {"RETIRED", "SUPERSEDED"}:
        reason = f"STATE_{state}"
    elif state == "DRAFT":
        reason = "STATE_DRAFT"
    elif not within:
        reason = "OUTSIDE_EFFECTIVE_WINDOW"
    else:
        reason = "EFFECTIVE_WINDOW_MATCH"
    return ActiveWindowCheck(
        rev_id=str(row["rev_id"]),
        query_ts=query_ts,
        within_interval=within and state == "EFFECTIVE",
        lifecycle_state=state,
        reason_code=reason,
    )
