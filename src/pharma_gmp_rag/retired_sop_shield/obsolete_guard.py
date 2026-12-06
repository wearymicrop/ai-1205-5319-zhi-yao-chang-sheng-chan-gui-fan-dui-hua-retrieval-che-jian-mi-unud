"""Guard engine blocking retired, superseded, or out-of-window SOP citations."""

from __future__ import annotations

from typing import Any

from ..sop_version_chain.service import SopVersionChainService
from .contracts import InterceptedCitation, ShieldBatchReport, ShieldPolicy, ShieldVerdict


def screen_clause_candidates(
    clauses: list[dict[str, Any]],
    query_ts: str,
    chain_service: SopVersionChainService,
    policy: ShieldPolicy | None = None,
) -> tuple[list[dict[str, Any]], ShieldBatchReport]:
    """Filter out clauses from retired/superseded/out-of-window revisions before retrieval."""
    cfg = policy or ShieldPolicy()
    active: list[dict[str, Any]] = []
    tickets_by_rev: dict[str, InterceptedCitation] = {}
    window_cache: dict[str, tuple[bool, str, str | None]] = {}

    for clause in clauses:
        rev_id = str(clause["rev_id"])
        doc_family = str(clause["doc_family"])
        state = str(clause["lifecycle_state"])
        if rev_id not in window_cache:
            win = chain_service.check_point_in_time(rev_id, query_ts)
            if state in cfg.blocked_states and not (
                cfg.allow_superseded_historical_lookup and state == "SUPERSEDED"
            ):
                permitted = False
                reason = f"RETIRED_SOP_BLOCKED:{state}" if state in {"RETIRED", "SUPERSEDED"} else "DRAFT_SOP_BLOCKED"
            elif not win.within_interval:
                permitted = False
                reason = f"OUTSIDE_EFFECTIVE_WINDOW:{win.reason_code}"
            else:
                permitted = True
                reason = "ACTIVE_EFFECTIVE"

            successor_id: str | None = None
            if not permitted and cfg.redirect_to_effective_successor:
                latest = chain_service.resolve_latest_effective(doc_family, query_ts)
                if latest is not None and str(latest["rev_id"]) != rev_id:
                    successor_id = str(latest["rev_id"])
            window_cache[rev_id] = (permitted, reason, successor_id)

        permitted, reason, successor_id = window_cache[rev_id]
        if permitted:
            active.append(clause)
        elif rev_id not in tickets_by_rev:
            tickets_by_rev[rev_id] = InterceptedCitation(
                rev_id=rev_id,
                doc_family=doc_family,
                lifecycle_state=state,
                reason_code=reason,
                successor_rev_id=successor_id,
                query_ts=query_ts,
            )

    ordered_tickets = tuple(tickets_by_rev[k] for k in sorted(tickets_by_rev))
    report = ShieldBatchReport(
        query_ts=query_ts,
        total_inspected=len(clauses),
        active_count=len(active),
        intercepted=ordered_tickets,
    )
    return active, report


def verify_single_citation(
    rev_id: str,
    clause_id: str,
    query_ts: str,
    chain_service: SopVersionChainService,
    policy: ShieldPolicy | None = None,
) -> ShieldVerdict:
    """Validate whether a specific SOP revision citation is permitted at query_ts."""
    cfg = policy or ShieldPolicy()
    win = chain_service.check_point_in_time(rev_id, query_ts)
    row = chain_service.get_revision(rev_id)
    if row is None:
        return ShieldVerdict(clause_id=clause_id, rev_id=rev_id, permitted=False, reason_code="UNKNOWN_SOP_REVISION")
    state = str(row["lifecycle_state"])
    if state in cfg.blocked_states and not (cfg.allow_superseded_historical_lookup and state == "SUPERSEDED"):
        succ = chain_service.resolve_latest_effective(str(row["doc_family"]), query_ts)
        return ShieldVerdict(
            clause_id=clause_id,
            rev_id=rev_id,
            permitted=False,
            reason_code=f"RETIRED_SOP_BLOCKED:{state}",
            successor_rev_id=str(succ["rev_id"]) if succ and str(succ["rev_id"]) != rev_id else None,
        )
    if not win.within_interval:
        succ = chain_service.resolve_latest_effective(str(row["doc_family"]), query_ts)
        return ShieldVerdict(
            clause_id=clause_id,
            rev_id=rev_id,
            permitted=False,
            reason_code=f"OUTSIDE_EFFECTIVE_WINDOW:{win.reason_code}",
            successor_rev_id=str(succ["rev_id"]) if succ and str(succ["rev_id"]) != rev_id else None,
        )
    return ShieldVerdict(clause_id=clause_id, rev_id=rev_id, permitted=True, reason_code="ACTIVE_EFFECTIVE")
