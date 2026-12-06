"""Command-line interface for pharma_gmp_rag compliance verification."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from .batch_doc_retriever.contracts import PolicyConfig, RetrievalRequest
from .batch_doc_retriever.service import BatchDocRetrieverService
from .clause_ground_check.contracts import DraftClaim
from .clause_ground_check.service import ClauseGroundCheckService
from .core.gmp_sqlite import GmpLedgerStore, OptimisticRevisionConflict
from .gmp_evidence_store.contracts import ComplianceSessionInput
from .gmp_evidence_store.service import GmpEvidenceStoreService
from .qa_turn_resolver.contracts import TurnMemoryEntry
from .qa_turn_resolver.service import QaTurnResolverService
from .retired_sop_shield.service import RetiredSopShieldService
from .sop_version_chain.contracts import IntervalOverlapError, SopRevisionSpec
from .sop_version_chain.service import SopVersionChainService
from .suite_clearance_acl.contracts import SuiteCredential
from .suite_clearance_acl.service import SuiteClearanceService


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_policy_bundle(policy_path: Path | None = None) -> tuple[PolicyConfig, dict[str, tuple[str, ...]], float]:
    path = policy_path or Path(os.environ.get("GMP_POLICY_PATH", _project_root() / "configs" / "gmp_policy.json"))
    if not path.is_file():
        return PolicyConfig(), {}, 0.42
    raw = json.loads(path.read_text(encoding="utf-8"))
    cfg = PolicyConfig(
        code_version=str(raw.get("code_version", "0.1.0")),
        rrf_k=int(raw.get("rrf_k", 60)),
        dense_weight=float(raw.get("dense_weight", 0.48)),
        lexical_weight=float(raw.get("lexical_weight", 0.52)),
        bm25_k1=float(raw.get("bm25_k1", 1.35)),
        bm25_b=float(raw.get("bm25_b", 0.75)),
        softmax_temperature=float(raw.get("softmax_temperature", 0.65)),
        top_k_default=int(raw.get("top_k_default", 6)),
        cache_max_entries=int(raw.get("cache_max_entries", 256)),
    )
    hierarchy = {k: tuple(v) for k, v in raw.get("suite_hierarchy", {}).items()}
    min_overlap = float(raw.get("min_grounding_overlap", 0.42))
    return cfg, hierarchy, min_overlap


def build_runtime(db_path: str | Path, policy_path: Path | None = None) -> dict[str, Any]:
    cfg, hierarchy, min_overlap = load_policy_bundle(policy_path)
    store = GmpLedgerStore(db_path)
    turn_svc = QaTurnResolverService()
    acl_svc = SuiteClearanceService(hierarchy=hierarchy or None)
    chain_svc = SopVersionChainService(store)
    shield_svc = RetiredSopShieldService(chain_svc)
    retriever_svc = BatchDocRetrieverService(store, acl_svc, shield_svc, policy=cfg)
    ground_svc = ClauseGroundCheckService(min_overlap=min_overlap)
    evidence_svc = GmpEvidenceStoreService(store, turn_svc, chain_svc, retriever_svc, ground_svc)
    return {
        "store": store,
        "turn": turn_svc,
        "acl": acl_svc,
        "chain": chain_svc,
        "shield": shield_svc,
        "retriever": retriever_svc,
        "ground": ground_svc,
        "evidence": evidence_svc,
    }


def seed_sample_corpus(runtime: dict[str, Any], sample_dir: Path | None = None) -> int:
    sdir = sample_dir or (_project_root() / "sample_data")
    sop_path = sdir / "sop_revisions.json"
    if not sop_path.is_file():
        return 0
    items = json.loads(sop_path.read_text(encoding="utf-8"))
    chain_svc: SopVersionChainService = runtime["chain"]
    inserted = 0
    for item in items:
        if runtime["store"].fetch_revision(item["rev_id"]) is not None:
            continue
        spec = SopRevisionSpec(
            rev_id=item["rev_id"],
            doc_family=item["doc_family"],
            version_num=int(item["version_num"]),
            prev_rev_id=item.get("prev_rev_id"),
            lifecycle_state=item["lifecycle_state"],
            effective_from=item["effective_from"],
            retired_at=item.get("retired_at"),
            suite_clearance=item["suite_clearance"],
            security_tier=int(item["security_tier"]),
            title=item["title"],
            body_text=item["body_text"],
        )
        chain_svc.register_revision(spec)
        inserted += 1
    return inserted


def _handle_demo(args: argparse.Namespace) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = args.db_path or str(Path(tmpdir) / "gmp_demo.sqlite")
        rt = build_runtime(db_file)
        seeded = seed_sample_corpus(rt)
        cred = SuiteCredential(
            operator_id="OP-FILL-102",
            role="STERILE_SUPERVISOR",
            primary_suite="A_STERILE_FILL",
            max_tier=3,
        )
        turn1 = TurnMemoryEntry(
            turn_idx=1,
            utterance="批次 LOT-20260615A 在无菌灌装线 EQP-AC-04 出现湿热灭菌釜F0值偏低至13.2分钟，偏差单 DEV-9921 能否直接重灭菌放行？",
        )
        report1 = rt["evidence"].verify_and_record(
            ComplianceSessionInput(
                audit_id="AUD-DEMO-T1",
                session_id="SESS-DEMO-881",
                turn_idx=1,
                utterance=turn1.utterance,
                credential=cred,
                query_ts="2026-06-15T09:30:00Z",
                draft_claims=(
                    DraftClaim(
                        sentence_idx=1,
                        claim_text="湿热灭菌釜F0值低于15.0分钟时严禁直接重灭菌放行，必须锁定该批次并由质量受权人QP启动CAPA调查。",
                    ),
                ),
            )
        )
        report2 = rt["evidence"].verify_and_record(
            ComplianceSessionInput(
                audit_id="AUD-DEMO-T2",
                session_id="SESS-DEMO-881",
                turn_idx=2,
                utterance="该批次同时伴随A级层流区与B级背景区正压差低于15Pa持续超过3分钟，如何处置？",
                credential=cred,
                query_ts="2026-06-15T09:32:00Z",
                history=(turn1,),
                draft_claims=(
                    DraftClaim(
                        sentence_idx=1,
                        claim_text="A级层流区与B级背景区正压差低于15Pa持续超过3分钟，立即中止灌装线并隔离受影响西林瓶。",
                    ),
                ),
            )
        )
        return {
            "mode": "demo",
            "seeded_revisions": seeded,
            "turn_1": report1.to_dict(),
            "turn_2": report2.to_dict(),
        }


def _handle_degraded(args: argparse.Namespace) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = args.db_path or str(Path(tmpdir) / "gmp_degraded.sqlite")
        rt = build_runtime(db_file)
        seed_sample_corpus(rt)

        # 1. Cross-suite ACL violation + retired SOP attempt
        solid_cred = SuiteCredential(
            operator_id="OP-SOLID-309",
            role="TABLETING_LEAD",
            primary_suite="C_SOLID_DOSE",
            max_tier=2,
        )
        cross_suite_report = rt["evidence"].verify_and_record(
            ComplianceSessionInput(
                audit_id="AUD-DEG-ACL",
                session_id="SESS-DEG-1",
                turn_idx=1,
                utterance="A级无菌灌装线灭菌釜F0值低于15.0分钟能否重灭菌放行？",
                credential=solid_cred,
                query_ts="2026-06-15T10:00:00Z",
                draft_claims=(
                    DraftClaim(
                        sentence_idx=1,
                        claim_text="湿热灭菌釜F0值低于15.0分钟时严禁直接重灭菌放行，必须锁定该批次并由质量受权人QP启动CAPA调查。",
                    ),
                    DraftClaim(
                        sentence_idx=2,
                        claim_text="湿热灭菌釜F0值低于12.0分钟时，允许直接重灭菌一次并按常规放行。",
                        cited_rev_id="SOP-STER-201-v1",
                    ),
                ),
            )
        )

        # 2. CAS lock conflict
        cas_conflict = ""
        try:
            rt["chain"].transition_revision("SOP-STER-201-v2", expected_lock_seq=99, new_state="RETIRED")
        except OptimisticRevisionConflict as exc:
            cas_conflict = str(exc)

        # 3. Overlapping UTC window rejection
        overlap_error = ""
        try:
            rt["chain"].register_revision(
                SopRevisionSpec(
                    rev_id="SOP-STER-201-v3-BAD",
                    doc_family="SOP-STER-201",
                    version_num=3,
                    prev_rev_id="SOP-STER-201-v2",
                    lifecycle_state="EFFECTIVE",
                    effective_from="2026-05-01T00:00:00Z",
                    retired_at=None,
                    suite_clearance="A_STERILE_FILL",
                    security_tier=3,
                    title="Overlapping draft",
                    body_text="1. 冲突窗口测试条款。",
                )
            )
        except IntervalOverlapError as exc:
            overlap_error = str(exc)

        return {
            "mode": "degraded",
            "cross_suite_and_retired": cross_suite_report.to_dict(),
            "cas_conflict_detected": cas_conflict,
            "interval_overlap_detected": overlap_error,
        }


def _handle_ingest_sop(args: argparse.Namespace) -> dict[str, Any]:
    rt = build_runtime(args.db_path)
    payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
    items = payload if isinstance(payload, list) else [payload]
    results = []
    for item in items:
        res = rt["chain"].register_revision(
            SopRevisionSpec(
                rev_id=item["rev_id"],
                doc_family=item["doc_family"],
                version_num=int(item["version_num"]),
                prev_rev_id=item.get("prev_rev_id"),
                lifecycle_state=item["lifecycle_state"],
                effective_from=item["effective_from"],
                retired_at=item.get("retired_at"),
                suite_clearance=item["suite_clearance"],
                security_tier=int(item["security_tier"]),
                title=item["title"],
                body_text=item["body_text"],
            )
        )
        results.append(res)
    return {"mode": "ingest-sop", "ingested": results}


def _handle_verify_turn(args: argparse.Namespace) -> dict[str, Any]:
    rt = build_runtime(args.db_path)
    if args.seed_samples:
        seed_sample_corpus(rt)
    cred = SuiteCredential(
        operator_id=args.operator_id,
        role=args.role,
        primary_suite=args.suite,
        max_tier=int(args.tier),
    )
    resolved = rt["turn"].resolve(session_id=args.session_id, turn_idx=1, utterance=args.query)
    bundle = rt["retriever"].retrieve(
        RetrievalRequest(
            query_text=resolved.rewritten_query,
            query_terms=resolved.query_terms,
            credential=cred,
            query_ts=args.at_utc,
            top_k=args.top_k,
        )
    )
    claims = [DraftClaim(sentence_idx=i + 1, claim_text=c) for i, c in enumerate(args.claim or [])]
    if not claims and bundle.hits:
        claims = [DraftClaim(sentence_idx=1, claim_text=bundle.hits[0].clause_text)]
    report = rt["evidence"].verify_and_record(
        ComplianceSessionInput(
            audit_id=args.audit_id,
            session_id=args.session_id,
            turn_idx=1,
            utterance=args.query,
            credential=cred,
            query_ts=args.at_utc,
            draft_claims=tuple(claims),
            top_k=args.top_k,
        )
    )
    return {"mode": "verify-turn", "report": report.to_dict()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pharma-gmp-rag", description="Pharmaceutical GMP SOP RAG compliance CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end GMP multi-turn compliance demo")
    p_demo.add_argument("--db-path", default="", help="Optional SQLite path (defaults to temp dir)")

    p_deg = sub.add_parser("degraded", help="Run degraded rejection scenarios (ACL, retired SOP, CAS, overlap)")
    p_deg.add_argument("--db-path", default="", help="Optional SQLite path (defaults to temp dir)")

    p_ing = sub.add_parser("ingest-sop", help="Register one or more SOP revision JSON records")
    p_ing.add_argument("--db-path", required=True, help="Target SQLite WAL database path")
    p_ing.add_argument("--file", required=True, help="JSON file containing SOP revision spec(s)")

    p_ver = sub.add_parser("verify-turn", help="Verify a QA deviation query and draft claims")
    p_ver.add_argument("--db-path", required=True, help="SQLite WAL database path")
    p_ver.add_argument("--suite", required=True, help="Operator suite clearance")
    p_ver.add_argument("--tier", type=int, default=3, help="Operator max security tier")
    p_ver.add_argument("--operator-id", default="OP-CLI-001")
    p_ver.add_argument("--role", default="QUALIFIED_PERSON")
    p_ver.add_argument("--session-id", default="SESS-CLI")
    p_ver.add_argument("--audit-id", default="AUD-CLI-001")
    p_ver.add_argument("--query", required=True, help="QP deviation question")
    p_ver.add_argument("--at-utc", default="2026-06-15T12:00:00Z")
    p_ver.add_argument("--top-k", type=int, default=5)
    p_ver.add_argument("--claim", action="append", help="Draft compliance sentence to verify")
    p_ver.add_argument("--seed-samples", action="store_true", help="Seed built-in sample SOPs if absent")
    return parser


_COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "demo": _handle_demo,
    "degraded": _handle_degraded,
    "ingest-sop": _handle_ingest_sop,
    "verify-turn": _handle_verify_turn,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = _COMMAND_HANDLERS[args.command]
    result = handler(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
