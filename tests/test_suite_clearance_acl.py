"""Unit tests for suite_clearance_acl subpackage (including  pre-filter)."""

from __future__ import annotations

import unittest

from pharma_gmp_rag.suite_clearance_acl import (
    DelegatedGrant,
    DelegationOrder,
    DelegationRegistry,
    DelegationRegistryError,
    SuiteClearanceService,
    SuiteCredential,
)


class TestSuiteClearanceAcl(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SuiteClearanceService()

    def test_sterile_fill_includes_aseptic_prep_not_solid_dose(self) -> None:
        cred = SuiteCredential("OP-1", "SUPERVISOR", "A_STERILE_FILL", max_tier=3)
        spec = self.svc.compile_prefilter(cred, "2026-06-15T08:00:00Z")
        self.assertIn("A_STERILE_FILL", spec.allowed_suites)
        self.assertIn("B_ASEPTIC_PREP", spec.allowed_suites)
        self.assertNotIn("C_SOLID_DOSE", spec.allowed_suites)
        self.assertNotIn("D_WAREHOUSE", spec.allowed_suites)

    def test_solid_dose_operator_denied_sterile_suite(self) -> None:
        cred = SuiteCredential("OP-3", "TABLETING", "C_SOLID_DOSE", max_tier=2)
        verdict = self.svc.check_access(cred, "A_STERILE_FILL", 3, "2026-06-15T08:00:00Z")
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.reason_code, "CROSS_SUITE_ACL_DENIED")

    def test_security_tier_insufficient_blocked(self) -> None:
        cred = SuiteCredential("OP-2", "JUNIOR_STERILE", "A_STERILE_FILL", max_tier=2)
        verdict = self.svc.check_access(cred, "A_STERILE_FILL", 4, "2026-06-15T08:00:00Z")
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.reason_code, "SECURITY_TIER_INSUFFICIENT")

    def test_temporary_delegation_active_and_expired_windows(self) -> None:
        grant = DelegatedGrant(
            suite_code="C_SOLID_DOSE",
            granted_at="2026-06-15T08:00:00Z",
            expires_at="2026-06-15T12:00:00Z",
            max_tier=2,
        )
        cred = SuiteCredential("OP-4", "AUDITOR", "D_WAREHOUSE", max_tier=3, delegated_grants=(grant,))
        active = self.svc.check_access(cred, "C_SOLID_DOSE", 2, "2026-06-15T09:00:00Z")
        expired = self.svc.check_access(cred, "C_SOLID_DOSE", 2, "2026-06-15T12:00:00Z")
        self.assertTrue(active.allowed)
        self.assertFalse(expired.allowed)
        self.assertEqual(expired.reason_code, "DELEGATION_EXPIRED")

    def test_prefilter_blocks_cross_suite_before_ranking(self) -> None:
        # Unauthorized high-tier records are stripped prior to retrieval ranking.
        cred = SuiteCredential("OP-3", "TABLETING", "C_SOLID_DOSE", max_tier=2)
        candidates = [
            {"rev_id": "SOP-STER-1", "suite_clearance": "A_STERILE_FILL", "security_tier": 3},
            {"rev_id": "SOP-SOL-1", "suite_clearance": "C_SOLID_DOSE", "security_tier": 2},
            {"rev_id": "SOP-SOL-HI", "suite_clearance": "C_SOLID_DOSE", "security_tier": 4},
        ]
        permitted, audit = self.svc.prefilter_clauses(cred, candidates, "2026-06-15T08:00:00Z")
        self.assertEqual([c["rev_id"] for c in permitted], ["SOP-SOL-1"])
        self.assertEqual(audit.denial_reasons["SOP-STER-1"], "CROSS_SUITE_ACL_DENIED")
        self.assertEqual(audit.denial_reasons["SOP-SOL-HI"], "SECURITY_TIER_INSUFFICIENT")

    def test_unknown_primary_suite_raises(self) -> None:
        cred = SuiteCredential("OP-X", "NONE", "Z_UNKNOWN", max_tier=1)
        with self.assertRaises(ValueError):
            self.svc.compile_prefilter(cred, "2026-06-15T08:00:00Z")


class TestDelegationCeilingAdjudication(unittest.TestCase):
    """The delegation order, not the post, caps the delegated suite — but only it."""

    def setUp(self) -> None:
        self.svc = SuiteClearanceService()
        self.svc.issue_delegation(
            DelegationOrder(
                grant_id="DG-HI",
                operator_id="OP-SOLID",
                suite_code="A_STERILE_FILL",
                granted_at="2026-06-15T08:00:00Z",
                expires_at="2026-06-15T12:00:00Z",
                max_tier=4,
                issued_by="QP",
            )
        )
        self.cred = self.svc.credential_for(
            "OP-SOLID", "TABLETING_LEAD", "C_SOLID_DOSE", 2, "2026-06-15T09:00:00Z"
        )

    def test_delegation_tier_above_post_opens_delegated_suite_ceiling(self) -> None:
        # Post tier is 2, the delegation order opens the sterile suite up to 4.
        verdict = self.svc.check_access(self.cred, "A_STERILE_FILL", 4, "2026-06-15T09:00:00Z")
        self.assertTrue(verdict.allowed)
        self.assertEqual(verdict.effective_tier, 4)
        self.assertEqual(verdict.grant_id, "DG-HI")

    def test_delegation_does_not_diffuse_beyond_delegated_suite(self) -> None:
        # The native post suite remains capped at the post tier — no over-reach.
        spec = self.svc.compile_prefilter(self.cred, "2026-06-15T09:00:00Z")
        self.assertEqual(spec.effective_tier_by_suite["C_SOLID_DOSE"], 2)
        self.assertEqual(spec.effective_tier_by_suite["A_STERILE_FILL"], 4)
        denied = self.svc.check_access(self.cred, "C_SOLID_DOSE", 3, "2026-06-15T09:00:00Z")
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason_code, "SECURITY_TIER_INSUFFICIENT")

    def test_delegation_ceiling_is_enforced_not_open_ended(self) -> None:
        # Above the order's own tier is still denied — the ceiling is not unlimited.
        verdict = self.svc.check_access(self.cred, "A_STERILE_FILL", 5, "2026-06-15T09:00:00Z")
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.reason_code, "SECURITY_TIER_INSUFFICIENT")
        self.assertEqual(verdict.effective_tier, 4)

    def test_prefilter_and_single_clause_share_one_ceiling(self) -> None:
        # A clause allowed by single-clause auth can never be pre-filtered away,
        # and a denied clause can never survive into candidates.
        candidates = [
            {"rev_id": "ST4", "suite_clearance": "A_STERILE_FILL", "security_tier": 4},
            {"rev_id": "ST5", "suite_clearance": "A_STERILE_FILL", "security_tier": 5},
            {"rev_id": "SOL2", "suite_clearance": "C_SOLID_DOSE", "security_tier": 2},
            {"rev_id": "SOL3", "suite_clearance": "C_SOLID_DOSE", "security_tier": 3},
        ]
        permitted, audit = self.svc.prefilter_clauses(
            self.cred, candidates, "2026-06-15T09:00:00Z"
        )
        permitted_ids = [c["rev_id"] for c in permitted]
        self.assertEqual(sorted(permitted_ids), ["SOL2", "ST4"])
        for item in permitted:
            single = self.svc.check_access(
                self.cred,
                str(item["suite_clearance"]),
                int(item["security_tier"]),
                "2026-06-15T09:00:00Z",
            )
            self.assertTrue(single.allowed, msg=item["rev_id"])
        self.assertEqual(audit.denial_reasons["ST5"], "SECURITY_TIER_INSUFFICIENT")
        self.assertEqual(audit.denial_reasons["SOL3"], "SECURITY_TIER_INSUFFICIENT")

    def test_storage_boundary_tiers_match_per_suite_ceiling(self) -> None:
        spec = self.svc.compile_prefilter(self.cred, "2026-06-15T09:00:00Z")
        # Global scalar is the strongest ceiling needed; per-suite map is the
        # exact predicate the storage SQL must apply.
        self.assertEqual(spec.max_tier, 4)
        self.assertEqual(
            spec.effective_tier_by_suite["A_STERILE_FILL"],
            spec.effective_tier_by_suite["B_ASEPTIC_PREP"],
        )


class TestDelegationRevocation(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = DelegationRegistry()
        self.svc = SuiteClearanceService(registry=self.registry)
        self.order = DelegationOrder(
            grant_id="DG-REV",
            operator_id="OP-9",
            suite_code="A_STERILE_FILL",
            granted_at="2026-06-15T08:00:00Z",
            expires_at="2026-06-15T18:00:00Z",
            max_tier=3,
        )
        self.registry.issue_order(self.order)

    def _cred(self) -> SuiteCredential:
        return self.svc.credential_for("OP-9", "AUDITOR", "D_WAREHOUSE", 1, "2026-06-15T09:00:00Z")

    def test_revocation_blocks_after_revocation_timestamp(self) -> None:
        self.registry.revoke_order("DG-REV", "2026-06-15T10:00:00Z", "QP")
        cred = self.svc.credential_for("OP-9", "AUDITOR", "D_WAREHOUSE", 1, "2026-06-15T11:00:00Z")
        verdict = self.svc.check_access(cred, "A_STERILE_FILL", 3, "2026-06-15T11:00:00Z")
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.reason_code, "DELEGATION_REVOKED")
        spec = self.svc.compile_prefilter(cred, "2026-06-15T11:00:00Z")
        self.assertIn("DG-REV", spec.revoked_delegations)
        self.assertNotIn("A_STERILE_FILL", spec.allowed_suites)

    def test_revocation_does_not_invalidate_earlier_point_in_time(self) -> None:
        # Revoked at 10:00 but the query is 09:00 — delegation stays valid.
        self.registry.revoke_order("DG-REV", "2026-06-15T10:00:00Z", "QP")
        snap_cred = self.svc.snapshot_credential(
            "OP-9", "AUDITOR", "D_WAREHOUSE", 1, "2026-06-15T09:00:00Z"
        )
        verdict = self.svc.check_access(snap_cred, "A_STERILE_FILL", 3, "2026-06-15T09:00:00Z")
        self.assertTrue(verdict.allowed)

    def test_double_revoke_rejected(self) -> None:
        self.registry.revoke_order("DG-REV", "2026-06-15T10:00:00Z", "QP")
        with self.assertRaises(DelegationRegistryError):
            self.registry.revoke_order("DG-REV", "2026-06-15T11:00:00Z", "QP")

    def test_duplicate_issue_and_bad_window_rejected(self) -> None:
        with self.assertRaises(DelegationRegistryError):
            self.registry.issue_order(self.order)
        with self.assertRaises(DelegationRegistryError):
            self.registry.issue_order(
                DelegationOrder(
                    grant_id="DG-BAD",
                    operator_id="OP-9",
                    suite_code="C_SOLID_DOSE",
                    granted_at="2026-06-15T12:00:00Z",
                    expires_at="2026-06-15T12:00:00Z",
                    max_tier=1,
                )
            )

    def test_invalidation_hook_fires_on_issue_and_revoke(self) -> None:
        events: list[str] = []
        self.registry.add_invalidation_hook(events.append)
        self.registry.issue_order(
            DelegationOrder(
                grant_id="DG-2",
                operator_id="OP-9",
                suite_code="C_SOLID_DOSE",
                granted_at="2026-06-15T08:00:00Z",
                expires_at="2026-06-15T18:00:00Z",
                max_tier=2,
            )
        )
        self.registry.revoke_order("DG-2", "2026-06-15T09:00:00Z", "QP")
        self.assertEqual(events, ["DG-2", "DG-2"])
        self.assertEqual(self.registry.revision, 3)

    def test_denied_clause_never_enters_candidates_after_revoke(self) -> None:
        cred_before = self._cred()
        candidates = [
            {"rev_id": "ST3", "suite_clearance": "A_STERILE_FILL", "security_tier": 3},
        ]
        permitted, _ = self.svc.prefilter_clauses(
            cred_before, candidates, "2026-06-15T09:00:00Z"
        )
        self.assertEqual(len(permitted), 1)

        self.registry.revoke_order("DG-REV", "2026-06-15T10:00:00Z", "QP")
        cred_after = self.svc.credential_for(
            "OP-9", "AUDITOR", "D_WAREHOUSE", 1, "2026-06-15T11:00:00Z"
        )
        permitted_after, audit = self.svc.prefilter_clauses(
            cred_after, candidates, "2026-06-15T11:00:00Z"
        )
        self.assertEqual(permitted_after, [])
        self.assertEqual(audit.denial_reasons["ST3"], "DELEGATION_REVOKED")

    def test_half_open_window_and_revocation_boundaries(self) -> None:
        cred = self._cred()
        # Last second inside [granted_at, expires_at) is active.
        self.assertTrue(
            self.svc.check_access(cred, "A_STERILE_FILL", 3, "2026-06-15T17:59:59Z").allowed
        )
        # expires_at itself is outside the half-open window.
        expired = self.svc.check_access(cred, "A_STERILE_FILL", 3, "2026-06-15T18:00:00Z")
        self.assertFalse(expired.allowed)
        self.assertEqual(expired.reason_code, "DELEGATION_EXPIRED")

        self.registry.revoke_order("DG-REV", "2026-06-15T10:00:00Z", "QP")
        cred_revoked = self.svc.credential_for(
            "OP-9", "AUDITOR", "D_WAREHOUSE", 1, "2026-06-15T10:00:00Z"
        )
        # Query instant == revocation instant: revocation is in effect.
        at_revoke = self.svc.check_access(
            cred_revoked, "A_STERILE_FILL", 3, "2026-06-15T10:00:00Z"
        )
        self.assertEqual(at_revoke.reason_code, "DELEGATION_REVOKED")
        # One second before revocation, the delegation still adjudicates valid.
        before_revoke = self.svc.check_access(
            cred_revoked, "A_STERILE_FILL", 3, "2026-06-15T09:59:59Z"
        )
        self.assertTrue(before_revoke.allowed)


class TestDelegationSnapshotReplay(unittest.TestCase):
    def test_snapshot_round_trip_preserves_active_and_revoked(self) -> None:
        registry = DelegationRegistry()
        registry.issue_order(
            DelegationOrder(
                grant_id="DG-S",
                operator_id="OP-1",
                suite_code="C_SOLID_DOSE",
                granted_at="2026-06-15T08:00:00Z",
                expires_at="2026-06-15T18:00:00Z",
                max_tier=2,
            )
        )
        svc = SuiteClearanceService(registry=registry)
        snapshot = svc.delegation_snapshot("OP-1", "2026-06-15T09:00:00Z")
        self.assertTrue(snapshot.views[0].active_at_query)

        registry.revoke_order("DG-S", "2026-06-15T10:00:00Z", "QP")
        # Frozen snapshot still reports active for the original query instant.
        self.assertTrue(snapshot.active_grants())
        live = svc.delegation_snapshot("OP-1", "2026-06-15T11:00:00Z")
        self.assertFalse(live.views[0].active_at_query)
        self.assertTrue(live.views[0].revoked)

        # Serialization round trip
        from pharma_gmp_rag.suite_clearance_acl import DelegationSnapshot

        restored = DelegationSnapshot.from_dict(snapshot.to_dict())
        self.assertEqual(restored.registry_revision, snapshot.registry_revision)
        self.assertEqual(
            restored.views[0].order.grant_id, snapshot.views[0].order.grant_id
        )


if __name__ == "__main__":
    unittest.main()
