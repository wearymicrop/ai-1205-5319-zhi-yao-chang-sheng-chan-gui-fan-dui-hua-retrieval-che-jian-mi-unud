"""Standard-library ThreadingHTTPServer API for pharma_gmp_rag."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .batch_doc_retriever.contracts import RetrievalRequest
from .clause_ground_check.contracts import DraftClaim
from .cli import build_runtime, seed_sample_corpus
from .core.gmp_sqlite import LedgerStorageError, OptimisticRevisionConflict
from .gmp_evidence_store.contracts import ComplianceSessionInput
from .qa_turn_resolver.contracts import TurnMemoryEntry
from .sop_version_chain.contracts import IntervalOverlapError, SopRevisionSpec
from .suite_clearance_acl.contracts import DelegatedGrant, SuiteCredential

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL corpus digest probe"},
    {"method": "GET", "path": "/routes", "summary": "List available API routes"},
    {"method": "GET", "path": "/api/sops", "summary": "List SOP revisions and chain audit"},
    {"method": "POST", "path": "/api/sops/promote", "summary": "CAS promote/retire an SOP revision"},
    {"method": "POST", "path": "/api/acl/check", "summary": "Evaluate suite clearance pre-filter"},
    {"method": "POST", "path": "/api/retrieve", "summary": "Execute pre-filtered hybrid RRF clause search"},
    {"method": "POST", "path": "/api/verify", "summary": "Run full multi-turn GMP compliance verification"},
    {"method": "GET", "path": "/api/evidence/<audit_id>", "summary": "Retrieve stored compliance audit record"},
)

_EVIDENCE_PATH_RE = re.compile(r"^/api/evidence/([A-Za-z0-9_.:-]+)$")


def _parse_credential(raw: dict[str, Any]) -> SuiteCredential:
    grants = tuple(
        DelegatedGrant(
            suite_code=str(g["suite_code"]),
            granted_at=str(g["granted_at"]),
            expires_at=str(g["expires_at"]),
            max_tier=int(g.get("max_tier", 2)),
        )
        for g in raw.get("delegated_grants", [])
    )
    return SuiteCredential(
        operator_id=str(raw.get("operator_id", "OP-ANON")),
        role=str(raw.get("role", "OPERATOR")),
        primary_suite=str(raw["primary_suite"]),
        max_tier=int(raw.get("max_tier", 1)),
        delegated_grants=grants,
    )


class GmpServerContext:
    """Shared runtime container attached to ThreadingHTTPServer."""

    def __init__(self, db_path: str | Path, seed_samples: bool = True) -> None:
        self.runtime = build_runtime(db_path)
        if seed_samples:
            seed_sample_corpus(self.runtime)


class GmpApiHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler backed by GmpServerContext."""

    server_version = "PharmaGmpRagHTTP/0.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    @property
    def ctx(self) -> GmpServerContext:
        return self.server.gmp_ctx  # type: ignore[attr-defined]

    def _send_json(self, status: int, payload: Any) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/healthz":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "pharma_gmp_rag",
                    "corpus_digest": self.ctx.runtime["store"].corpus_chain_digest(),
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
            return

        if path == "/api/sops":
            family = qs.get("doc_family", [None])[0]
            revs = self.ctx.runtime["store"].list_revisions(doc_family=family)
            audit = self.ctx.runtime["chain"].audit_family(family).to_dict() if family else None
            self._send_json(HTTPStatus.OK, {"revisions": revs, "chain_audit": audit})
            return

        if m := _EVIDENCE_PATH_RE.match(path):
            audit_id = m.group(1)
            rec = self.ctx.runtime["evidence"].get_audit(audit_id)
            if rec is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Audit record not found: {audit_id}"})
                return
            self._send_json(HTTPStatus.OK, rec)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET path: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return

        try:
            if path == "/api/sops/promote":
                updated = self.ctx.runtime["chain"].transition_revision(
                    rev_id=str(body["rev_id"]),
                    expected_lock_seq=int(body["expected_lock_seq"]),
                    new_state=str(body["new_state"]),
                    retired_at=body.get("retired_at"),
                    supersede_prev=bool(body.get("supersede_prev", True)),
                )
                self._send_json(HTTPStatus.OK, {"revision": updated})
                return

            if path == "/api/acl/check":
                cred = _parse_credential(body["credential"])
                at_utc = str(body["at_utc"])
                spec = self.ctx.runtime["acl"].compile_prefilter(cred, at_utc)
                decision = self.ctx.runtime["acl"].check_access(
                    cred,
                    target_suite=str(body["target_suite"]),
                    target_tier=int(body["target_tier"]),
                    at_utc=at_utc,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "allowed": decision.allowed,
                        "reason_code": decision.reason_code,
                        "allowed_suites": list(spec.allowed_suites),
                        "acl_digest": spec.acl_digest,
                    },
                )
                return

            if path == "/api/retrieve":
                cred = _parse_credential(body["credential"])
                resolved = self.ctx.runtime["turn"].resolve(
                    session_id=str(body.get("session_id", "SESS-HTTP")),
                    turn_idx=int(body.get("turn_idx", 1)),
                    utterance=str(body["utterance"]),
                )
                bundle = self.ctx.runtime["retriever"].retrieve(
                    RetrievalRequest(
                        query_text=resolved.rewritten_query,
                        query_terms=resolved.query_terms,
                        credential=cred,
                        query_ts=str(body["query_ts"]),
                        top_k=int(body.get("top_k", 6)),
                    )
                )
                self._send_json(HTTPStatus.OK, bundle.to_dict())
                return

            if path == "/api/verify":
                cred = _parse_credential(body["credential"])
                history = tuple(
                    TurnMemoryEntry(
                        turn_idx=int(h["turn_idx"]),
                        utterance=str(h["utterance"]),
                        suite_code=str(h.get("suite_code", "")),
                        extracted_entities=dict(h.get("extracted_entities", {})),
                    )
                    for h in body.get("history", [])
                )
                claims = tuple(
                    DraftClaim(
                        sentence_idx=int(c["sentence_idx"]),
                        claim_text=str(c["claim_text"]),
                        cited_rev_id=c.get("cited_rev_id"),
                    )
                    for c in body.get("draft_claims", [])
                )
                report = self.ctx.runtime["evidence"].verify_and_record(
                    ComplianceSessionInput(
                        audit_id=str(body["audit_id"]),
                        session_id=str(body["session_id"]),
                        turn_idx=int(body.get("turn_idx", 1)),
                        utterance=str(body["utterance"]),
                        credential=cred,
                        query_ts=str(body["query_ts"]),
                        draft_claims=claims,
                        history=history,
                        top_k=int(body.get("top_k", 6)),
                    )
                )
                self._send_json(HTTPStatus.OK, report.to_dict())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST path: {path}"})
        except OptimisticRevisionConflict as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc), "reason_code": "CAS_CONFLICT"})
        except IntervalOverlapError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc), "reason_code": "INTERVAL_OVERLAP"})
        except (KeyError, ValueError, LedgerStorageError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str | Path | None = None,
    seed_samples: bool = True,
) -> ThreadingHTTPServer:
    """Create configured ThreadingHTTPServer instance bound to host:port."""
    resolved_db = db_path or (
        Path(os.environ.get("GMP_DATA_DIR", tempfile.gettempdir())) / "pharma_gmp_rag.sqlite"
    )
    ctx = GmpServerContext(resolved_db, seed_samples=seed_samples)
    httpd = ThreadingHTTPServer((host, int(port)), GmpApiHandler)
    httpd.gmp_ctx = ctx  # type: ignore[attr-defined]
    return httpd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run pharma_gmp_rag HTTP API server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db-path", default="")
    args = parser.parse_args(argv)
    httpd = create_server(host=args.host, port=args.port, db_path=args.db_path or None, seed_samples=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
