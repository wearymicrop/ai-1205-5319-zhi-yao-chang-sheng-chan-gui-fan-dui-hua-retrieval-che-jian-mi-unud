"""Suite clearance hierarchy matrix and pre-filter predicate builder."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from .contracts import (
    AclFilterAudit,
    ClearanceDecision,
    PreFilterSpec,
    SuiteCredential,
)

DEFAULT_SUITE_HIERARCHY: dict[str, tuple[str, ...]] = {
    "QA_RELEASE_GLOBAL": ("A_STERILE_FILL", "B_ASEPTIC_PREP", "C_SOLID_DOSE", "D_WAREHOUSE"),
    "A_STERILE_FILL": ("A_STERILE_FILL", "B_ASEPTIC_PREP"),
    "B_ASEPTIC_PREP": ("B_ASEPTIC_PREP",),
    "C_SOLID_DOSE": ("C_SOLID_DOSE",),
    "D_WAREHOUSE": ("D_WAREHOUSE",),
}


def parse_utc_iso(ts: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string into an aware UTC datetime."""
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def build_prefilter_spec(
    credential: SuiteCredential,
    at_utc: str,
    hierarchy: dict[str, tuple[str, ...]] | None = None,
) -> PreFilterSpec:
    """Compile authorized suites and effective max tier at query_ts before vector ranking."""
    matrix = hierarchy or DEFAULT_SUITE_HIERARCHY
    if credential.primary_suite not in matrix:
        raise ValueError(f"Unknown primary suite: {credential.primary_suite}")
    query_dt = parse_utc_iso(at_utc)
    suites: set[str] = set(matrix[credential.primary_suite])
    tier_by_suite: dict[str, int] = {s: int(credential.max_tier) for s in suites}
    expired: list[str] = []

    for grant in credential.delegated_grants:
        if grant.suite_code not in matrix:
            continue
        start_dt = parse_utc_iso(grant.granted_at)
        end_dt = parse_utc_iso(grant.expires_at)
        if start_dt <= query_dt < end_dt:
            for expanded in matrix[grant.suite_code]:
                suites.add(expanded)
                prev = tier_by_suite.get(expanded, 0)
                tier_by_suite[expanded] = max(prev, min(int(credential.max_tier), int(grant.max_tier)))
        else:
            expired.append(grant.suite_code)

    sorted_suites = tuple(sorted(suites))
    digest_payload = {
        "operator_id": credential.operator_id,
        "role": credential.role,
        "suites": list(sorted_suites),
        "tier_by_suite": {k: tier_by_suite[k] for k in sorted_suites},
        "max_tier": int(credential.max_tier),
    }
    acl_digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]

    return PreFilterSpec(
        operator_id=credential.operator_id,
        allowed_suites=sorted_suites,
        max_tier=int(credential.max_tier),
        acl_digest=acl_digest,
        expired_delegations=tuple(sorted(set(expired))),
    )


def evaluate_clause_access(
    credential: SuiteCredential,
    target_suite: str,
    target_tier: int,
    at_utc: str,
    hierarchy: dict[str, tuple[str, ...]] | None = None,
) -> ClearanceDecision:
    """Authorize a single target suite and security tier against credential + active grants."""
    spec = build_prefilter_spec(credential, at_utc, hierarchy=hierarchy)
    if target_suite not in spec.allowed_suites:
        reason = "DELEGATION_EXPIRED" if target_suite in spec.expired_delegations else "CROSS_SUITE_ACL_DENIED"
        return ClearanceDecision(
            allowed=False,
            reason_code=reason,
            operator_id=credential.operator_id,
            target_suite=target_suite,
            target_tier=int(target_tier),
        )

    effective_tier = credential.max_tier
    matrix = hierarchy or DEFAULT_SUITE_HIERARCHY
    if target_suite not in matrix.get(credential.primary_suite, ()):
        query_dt = parse_utc_iso(at_utc)
        delegated_tiers = [
            g.max_tier
            for g in credential.delegated_grants
            if target_suite in matrix.get(g.suite_code, ())
            and parse_utc_iso(g.granted_at) <= query_dt < parse_utc_iso(g.expires_at)
        ]
        effective_tier = max(delegated_tiers) if delegated_tiers else 0

    if int(target_tier) > int(effective_tier):
        return ClearanceDecision(
            allowed=False,
            reason_code="SECURITY_TIER_INSUFFICIENT",
            operator_id=credential.operator_id,
            target_suite=target_suite,
            target_tier=int(target_tier),
        )

    return ClearanceDecision(
        allowed=True,
        reason_code="AUTHORIZED",
        operator_id=credential.operator_id,
        target_suite=target_suite,
        target_tier=int(target_tier),
    )


def audit_prefilter_candidates(
    credential: SuiteCredential,
    candidates: list[dict[str, object]],
    at_utc: str,
    hierarchy: dict[str, tuple[str, ...]] | None = None,
) -> tuple[list[dict[str, object]], AclFilterAudit]:
    """Filter candidate records strictly BEFORE scoring/top-k truncation."""
    spec = build_prefilter_spec(credential, at_utc, hierarchy=hierarchy)
    permitted: list[dict[str, object]] = []
    denied_ids: list[str] = []
    denial_reasons: dict[str, str] = {}

    for item in candidates:
        rev_id = str(item.get("rev_id", "UNKNOWN"))
        suite_code = str(item.get("suite_clearance", ""))
        sec_tier = int(item.get("security_tier", 99))
        verdict = evaluate_clause_access(credential, suite_code, sec_tier, at_utc, hierarchy=hierarchy)
        if verdict.allowed:
            permitted.append(item)
        else:
            if rev_id not in denial_reasons:
                denied_ids.append(rev_id)
                denial_reasons[rev_id] = verdict.reason_code

    audit = AclFilterAudit(
        pre_filter=spec,
        total_candidates=len(candidates),
        permitted_count=len(permitted),
        denied_rev_ids=tuple(denied_ids),
        denial_reasons=denial_reasons,
    )
    return permitted, audit
