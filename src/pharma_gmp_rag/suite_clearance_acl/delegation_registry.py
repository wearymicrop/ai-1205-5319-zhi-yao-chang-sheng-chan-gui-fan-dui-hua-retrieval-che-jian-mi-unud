"""In-memory delegation order registry with revocation and point-in-time snapshots.

The registry is the authoritative store of cross-suite temporary delegation
orders. Every mutation (issue / revoke) bumps a monotonic ``revision`` and
fires registered invalidation callbacks so retrieval caches are recomputed
immediately rather than serving entries that still carry the old ACL digest.

Only the standard library is used and all state is guarded by a re-entrant
lock, matching the threading model of the SQLite WAL store.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from .clearance_matrix import parse_utc_iso
from .contracts import (
    DelegatedGrant,
    DelegationOrder,
    DelegationSnapshot,
    DelegationView,
    RevocationRecord,
)


class DelegationRegistryError(RuntimeError):
    """Raised when a delegation order mutation violates registry invariants."""


class DelegationRegistry:
    """Append-only ledger of delegation orders and their revocations."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._orders: dict[str, DelegationOrder] = {}
        self._revocations: dict[str, RevocationRecord] = {}
        self._revision = 0
        self._invalidation_hooks: list[Callable[[str], None]] = []

    # ------------------------------------------------------------------ hooks
    def add_invalidation_hook(self, hook: Callable[[str], None]) -> None:
        """Register a callback fired after every issue/revoke mutation.

        The hook receives the mutated ``grant_id`` and runs while no registry
        lock is held, allowing cache layers to invalidate safely.
        """
        with self._lock:
            self._invalidation_hooks.append(hook)

    def _fire_hooks(self, grant_id: str) -> None:
        for hook in tuple(self._invalidation_hooks):
            hook(grant_id)

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    # ------------------------------------------------------------- mutations
    def issue_order(self, order: DelegationOrder) -> DelegationOrder:
        """Register a new delegation order after validating its time window."""
        start = parse_utc_iso(order.granted_at)
        end = parse_utc_iso(order.expires_at)
        if end <= start:
            raise DelegationRegistryError(
                f"Delegation {order.grant_id} expires_at must be strictly after granted_at"
            )
        if int(order.max_tier) < 0:
            raise DelegationRegistryError(f"Delegation {order.grant_id} max_tier cannot be negative")
        with self._lock:
            if order.grant_id in self._orders:
                raise DelegationRegistryError(f"Delegation order already exists: {order.grant_id}")
            self._orders[order.grant_id] = order
            self._revision += 1
        self._fire_hooks(order.grant_id)
        return order

    def revoke_order(
        self,
        grant_id: str,
        revoked_at: str,
        revoked_by: str,
        reason: str = "",
    ) -> RevocationRecord:
        """Mark a delegation order revoked; revocations are permanent facts."""
        with self._lock:
            if grant_id not in self._orders:
                raise DelegationRegistryError(f"Unknown delegation order: {grant_id}")
            existing = self._revocations.get(grant_id)
            if existing is not None:
                raise DelegationRegistryError(f"Delegation already revoked: {grant_id}")
            record = RevocationRecord(
                grant_id=grant_id,
                revoked_at=revoked_at,
                revoked_by=revoked_by,
                reason=reason,
            )
            self._revocations[grant_id] = record
            self._revision += 1
        self._fire_hooks(grant_id)
        return record

    # -------------------------------------------------------------- accessors
    def get_order(self, grant_id: str) -> DelegationOrder | None:
        with self._lock:
            return self._orders.get(grant_id)

    def is_revoked(self, grant_id: str) -> bool:
        with self._lock:
            return grant_id in self._revocations

    def list_orders(self, operator_id: str | None = None) -> tuple[DelegationOrder, ...]:
        with self._lock:
            orders = self._orders.values()
            if operator_id is not None:
                orders = [o for o in orders if o.operator_id == operator_id]
            return tuple(sorted(orders, key=lambda o: (o.operator_id, o.grant_id)))

    def list_revocations(self) -> tuple[RevocationRecord, ...]:
        with self._lock:
            return tuple(sorted(self._revocations.values(), key=lambda r: r.grant_id))

    def grants_for(self, operator_id: str) -> tuple[DelegatedGrant, ...]:
        """Return the *live* grant view for an operator, including revoked flags."""
        with self._lock:
            orders = [o for o in self._orders.values() if o.operator_id == operator_id]
            grants: list[DelegatedGrant] = []
            for order in sorted(orders, key=lambda o: o.grant_id):
                revocation = self._revocations.get(order.grant_id)
                grants.append(
                    DelegatedGrant(
                        suite_code=order.suite_code,
                        granted_at=order.granted_at,
                        expires_at=order.expires_at,
                        max_tier=int(order.max_tier),
                        grant_id=order.grant_id,
                        operator_id=order.operator_id,
                        revoked_at=revocation.revoked_at if revocation else None,
                        revoked_by=revocation.revoked_by if revocation else "",
                    )
                )
            return tuple(grants)

    def snapshot(self, operator_id: str, query_ts: str) -> DelegationSnapshot:
        """Freeze the resolved delegation state at ``query_ts`` for audit replay.

        Revocation is evaluated as an event with its own UTC timestamp: a
        delegation whose window contained the query time and which was revoked
        *after* the query is still recorded as active at that point in time.
        """
        query_dt = parse_utc_iso(query_ts)
        with self._lock:
            orders = sorted(
                (o for o in self._orders.values() if o.operator_id == operator_id),
                key=lambda o: o.grant_id,
            )
            views: list[DelegationView] = []
            for order in orders:
                revocation = self._revocations.get(order.grant_id)
                start_dt = parse_utc_iso(order.granted_at)
                end_dt = parse_utc_iso(order.expires_at)
                in_window = start_dt <= query_dt < end_dt
                revoked_now = revocation is not None
                # Revocation only bites at/after its own timestamp.
                revocation_effective = (
                    revoked_now and parse_utc_iso(revocation.revoked_at) <= query_dt
                )
                active = in_window and not revocation_effective
                views.append(
                    DelegationView(
                        order=order,
                        revoked=revoked_now,
                        revoked_at=revocation.revoked_at if revocation else None,
                        revoked_by=revocation.revoked_by if revocation else "",
                        active_at_query=active,
                    )
                )
            return DelegationSnapshot(
                query_ts=query_ts,
                registry_revision=self._revision,
                views=tuple(views),
            )

    def export_state(self) -> dict[str, Any]:
        """Return a JSON-serializable full state dump (for inspection/tests)."""
        with self._lock:
            return {
                "revision": self._revision,
                "orders": [
                    {
                        "grant_id": o.grant_id,
                        "operator_id": o.operator_id,
                        "suite_code": o.suite_code,
                        "granted_at": o.granted_at,
                        "expires_at": o.expires_at,
                        "max_tier": int(o.max_tier),
                        "issued_by": o.issued_by,
                        "reason": o.reason,
                    }
                    for o in sorted(self._orders.values(), key=lambda o: o.grant_id)
                ],
                "revocations": [
                    {
                        "grant_id": r.grant_id,
                        "revoked_at": r.revoked_at,
                        "revoked_by": r.revoked_by,
                        "reason": r.reason,
                    }
                    for r in sorted(self._revocations.values(), key=lambda r: r.grant_id)
                ],
            }
