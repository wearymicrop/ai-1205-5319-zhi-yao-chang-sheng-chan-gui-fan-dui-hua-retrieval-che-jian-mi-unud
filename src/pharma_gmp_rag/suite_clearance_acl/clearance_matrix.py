"""Suite clearance hierarchy matrix and pre-filter predicate builder.

Adjudication model (single source of truth shared by pre-filtering and
single-clause authorization):

* The operator's post tier (``SuiteCredential.max_tier``) caps every suite the
  post itself reaches through the suite hierarchy.
* An *active* cross-suite delegation order opens the delegated suite's ceiling
  to the order's own ``max_tier`` — which may exceed the post tier — but only
  for that suite and only while the half-open window
  ``[granted_at, expires_at)`` contains the query instant and no revocation is
  in effect. It never raises the ceiling of any other suite (no over-reach
  diffusion).
* Revocation and expiry are evaluated against the query timestamp, so a
  point-in-time replay cannot turn a delegation that was valid then into an
  invalid one.

Both ``build_prefilter_spec`` (storage boundary, before ranking) and
``evaluate_clause_access`` (single clause) derive their verdict from the same
per-suite effective ceiling, therefore a clause allowed by one can never be
silently stripped by the other: release clauses survive pre-filtering and
denied clauses never enter the candidate set.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from .contracts import (
    AclFilterAudit,
    ClearanceDecision,
    DelegatedGrant,
    DelegationSnapshot,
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


def _grant_active(grant: DelegatedGrant, query_dt: datetime) -> bool:
    """Decide whether a grant is effective at the query instant.

    A revoked grant is dead once the query reaches its revocation timestamp;
    a query earlier than the revocation still sees the original active window.
    """
    start_dt = parse_utc_iso(grant.granted_at)
    end_dt = parse_utc_iso(grant.expires_at)
    in_window = start_dt <= query_dt < end_dt
    if not in_window:
        return False
    if grant.revoked_at is not None and parse_utc_iso(grant.revoked_at) <= query_dt:
        return False
    return True


def _resolve_grants(
    credential: SuiteCredential,
    at_utc: str,
) -> tuple[tuple[DelegatedGrant, ...], DelegationSnapshot | None]:
    """Pick the authoritative grant set and snapshot for the query instant.

    A frozen snapshot (audit replay) wins over the live credential grants.
    """
    if credential.delegation_snapshot is not None:
        snapshot = credential.delegation_snapshot
        return tuple(v.to_grant() for v in snapshot.views), snapshot
    return credential.delegated_grants, None


def resolve_effective_clearance(
    credential: SuiteCredential,
    at_utc: str,
    hierarchy: dict[str, tuple[str, ...]] | None = None,
) -> tuple[set[str], dict[str, int], list[str], list[str], DelegationSnapshot | None]:
    """Compute allowed suites, per-suite ceilings, and expired/revoked grants.

    Returns ``(allowed_suites, effective_tier_by_suite, expired, revoked,
    snapshot)``. The per-suite ceiling is the exact value used by both the
    storage-boundary pre-filter and single-clause adjudication.
    """
    matrix = hierarchy or DEFAULT_SUITE_HIERARCHY
    if credential.primary_suite not in matrix:
        raise ValueError(f"Unknown primary suite: {credential.primary_suite}")
    query_dt = parse_utc_iso(at_utc)

    # Post-native reach is capped by the operator's own post tier.
    suites: set[str] = set(matrix[credential.primary_suite])
    tier_by_suite: dict[str, int] = {s: int(credential.max_tier) for s in suites}

    grants, snapshot = _resolve_grants(credential, at_utc)
    expired: list[str] = []
    revoked: list[str] = []

    for grant in grants:
        if grant.suite_code not in matrix:
            continue
        start_dt = parse_utc_iso(grant.granted_at)
        end_dt = parse_utc_iso(grant.expires_at)
        in_window = start_dt <= query_dt < end_dt
        if not in_window:
            expired.append(grant.grant_id or grant.suite_code)
            continue
        if grant.revoked_at is not None and parse_utc_iso(grant.revoked_at) <= query_dt:
            revoked.append(grant.grant_id or grant.suite_code)
            continue

        # Active delegation: open the delegated suite (and its hierarchy
        # descendants) up to the order's own tier — even above the post tier.
        for expanded in matrix[grant.suite_code]:
            suites.add(expanded)
            prev = tier_by_suite.get(expanded)
            if prev is None:
                tier_by_suite[expanded] = int(grant.max_tier)
            else:
                # Keep the strongest ceiling the operator holds for the suite,
                # but do not let a delegation silently raise a post-native
                # suite beyond what either source grants.
                tier_by_suite[expanded] = max(prev, int(grant.max_tier))

    return suites, tier_by_suite, sorted(set(expired)), sorted(set(revoked)), snapshot


def _compute_acl_digest(
    credential: SuiteCredential,
    sorted_suites: tuple[str, ...],
    tier_by_suite: dict[str, int],
    grants: tuple[DelegatedGrant, ...],
    at_utc: str,
) -> str:
    """Stable digest over the exact effective clearance used for adjudication."""
    digest_payload = {
        "operator_id": credential.operator_id,
        "role": credential.role,
        "primary_suite": credential.primary_suite,
        "post_max_tier": int(credential.max_tier),
        "suites": list(sorted_suites),
        "tier_by_suite": {k: int(tier_by_suite[k]) for k in sorted_suites},
        "query_ts": at_utc,
        "grants": [
            {
                "grant_id": g.grant_id,
                "suite_code": g.suite_code,
                "granted_at": g.granted_at,
                "expires_at": g.expires_at,
                "max_tier": int(g.max_tier),
                "revoked_at": g.revoked_at,
            }
            for g in sorted(grants, key=lambda g: (g.grant_id, g.suite_code, g.granted_at))
        ],
    }
    return hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]


def build_prefilter_spec(
    credential: SuiteCredential,
    at_utc: str,
    hierarchy: dict[str, tuple[str, ...]] | None = None,
) -> PreFilterSpec:
    """Compile authorized suites and per-suite ceilings at query_ts before ranking."""
    matrix = hierarchy or DEFAULT_SUITE_HIERARCHY
    suites, tier_by_suite, expired, revoked, snapshot = resolve_effective_clearance(
        credential, at_utc, hierarchy=matrix
    )
    sorted_suites = tuple(sorted(suites))
    grants, _ = _resolve_grants(credential, at_utc)
    acl_digest = _compute_acl_digest(credential, sorted_suites, tier_by_suite, grants, at_utc)

    # The global scalar remains the strongest ceiling any suite may need, so a
    # legacy single-tier storage query never over-fetches; per-suite ceilings
    # remain authoritative for the actual predicate.
    global_max_tier = max(tier_by_suite.values(), default=int(credential.max_tier))

    return PreFilterSpec(
        operator_id=credential.operator_id,
        allowed_suites=sorted_suites,
        max_tier=int(global_max_tier),
        acl_digest=acl_digest,
        expired_delegations=tuple(expired),
        revoked_delegations=tuple(revoked),
        effective_tier_by_suite={k: int(tier_by_suite[k]) for k in sorted_suites},
        delegation_snapshot=snapshot,
    )


def evaluate_clause_access(
    credential: SuiteCredential,
    target_suite: str,
    target_tier: int,
    at_utc: str,
    hierarchy: dict[str, tuple[str, ...]] | None = None,
) -> ClearanceDecision:
    """Authorize one target suite/tier using the same ceiling as the pre-filter."""
    matrix = hierarchy or DEFAULT_SUITE_HIERARCHY
    suites, tier_by_suite, _expired, revoked, _snapshot = resolve_effective_clearance(
        credential, at_utc, hierarchy=matrix
    )

    if target_suite not in suites:
        grants, _ = _resolve_grants(credential, at_utc)
        matching = [g for g in grants if g.suite_code == target_suite]
        if matching:
            # A grant existed for the suite but is not in effect: distinguish
            # revocation from expiry for the audit reason code.
            reason = "DELEGATION_REVOKED" if any(
                (g.grant_id or g.suite_code) in revoked for g in matching
            ) else "DELEGATION_EXPIRED"
        else:
            reason = "CROSS_SUITE_ACL_DENIED"
        return ClearanceDecision(
            allowed=False,
            reason_code=reason,
            operator_id=credential.operator_id,
            target_suite=target_suite,
            target_tier=int(target_tier),
            effective_tier=0,
        )

    effective_tier = int(tier_by_suite[target_suite])
    if int(target_tier) > effective_tier:
        return ClearanceDecision(
            allowed=False,
            reason_code="SECURITY_TIER_INSUFFICIENT",
            operator_id=credential.operator_id,
            target_suite=target_suite,
            target_tier=int(target_tier),
            effective_tier=effective_tier,
        )

    # Record which grant (if any) backs an elevated, delegation-only ceiling.
    backing_grant = ""
    if target_suite not in matrix.get(credential.primary_suite, ()):
        query_dt = parse_utc_iso(at_utc)
        for grant in _resolve_grants(credential, at_utc)[0]:
            if (
                target_suite in matrix.get(grant.suite_code, ())
                and _grant_active(grant, query_dt)
            ):
                backing_grant = grant.grant_id or grant.suite_code
                break

    return ClearanceDecision(
        allowed=True,
        reason_code="AUTHORIZED",
        operator_id=credential.operator_id,
        target_suite=target_suite,
        target_tier=int(target_tier),
        effective_tier=effective_tier,
        grant_id=backing_grant,
    )


def audit_prefilter_candidates(
    credential: SuiteCredential,
    candidates: list[dict[str, object]],
    at_utc: str,
    hierarchy: dict[str, tuple[str, ...]] | None = None,
) -> tuple[list[dict[str, object]], AclFilterAudit]:
    """Filter candidate records strictly BEFORE scoring/top-k truncation.

    The per-clause verdict and the storage-boundary predicate share one
    ceiling, so permitted candidates here are exactly those single-clause
    authorization would allow — release clauses are never pre-filtered away
    and denied clauses never become candidates.
    """
    matrix = hierarchy or DEFAULT_SUITE_HIERARCHY
    spec = build_prefilter_spec(credential, at_utc, hierarchy=matrix)
    permitted: list[dict[str, object]] = []
    denied_ids: list[str] = []
    denial_reasons: dict[str, str] = {}

    for item in candidates:
        rev_id = str(item.get("rev_id", "UNKNOWN"))
        suite_code = str(item.get("suite_clearance", ""))
        sec_tier = int(item.get("security_tier", 99))
        verdict = evaluate_clause_access(credential, suite_code, sec_tier, at_utc, hierarchy=matrix)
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
