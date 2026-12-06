"""Unit tests for suite_clearance_acl subpackage (including  pre-filter)."""

from __future__ import annotations

import unittest

from pharma_gmp_rag.suite_clearance_acl import (
    DelegatedGrant,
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


if __name__ == "__main__":
    unittest.main()
