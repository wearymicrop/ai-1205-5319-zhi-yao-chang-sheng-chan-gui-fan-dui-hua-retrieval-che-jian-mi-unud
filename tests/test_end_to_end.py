"""End-to-end CLI and ThreadingHTTPServer integration tests for pharma_gmp_rag."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from pharma_gmp_rag.cli import main as cli_main
from pharma_gmp_rag.server import create_server


class TestEndToEndPharmaGmpRag(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "e2e_gmp.sqlite"
        self.httpd = create_server(host="127.0.0.1", port=0, db_path=self.db_path, seed_samples=True)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3.0)
        self.tmpdir.cleanup()

    def _request_json(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self) -> None:
        code, health = self._request_json("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["service"], "pharma_gmp_rag")

        code_r, routes = self._request_json("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/verify", paths)
        self.assertIn("/api/sops/promote", paths)

    def test_http_verify_and_fetch_evidence(self) -> None:
        code, payload = self._request_json(
            "POST",
            "/api/verify",
            {
                "audit_id": "AUD-HTTP-1",
                "session_id": "SESS-HTTP-1",
                "turn_idx": 1,
                "utterance": "批次 LOT-20260615A 湿热灭菌釜F0值低于15.0分钟能否重灭菌？",
                "query_ts": "2026-06-15T10:00:00Z",
                "credential": {
                    "operator_id": "OP-FILL-102",
                    "role": "STERILE_SUPERVISOR",
                    "primary_suite": "A_STERILE_FILL",
                    "max_tier": 3,
                },
                "draft_claims": [
                    {
                        "sentence_idx": 1,
                        "claim_text": "湿热灭菌釜F0值低于15.0分钟时严禁直接重灭菌放行，必须锁定该批次并由质量受权人QP启动CAPA调查。",
                    }
                ],
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(payload["grounded_pass"])

        code_get, saved = self._request_json("GET", "/api/evidence/AUD-HTTP-1")
        self.assertEqual(code_get, 200)
        self.assertEqual(saved["audit_id"], "AUD-HTTP-1")

    def test_http_cross_suite_blocked_and_cas_conflict_returns_409(self) -> None:
        code, resp = self._request_json(
            "POST",
            "/api/retrieve",
            {
                "utterance": "无菌灌装线F0值15.0分钟",
                "query_ts": "2026-06-15T10:00:00Z",
                "credential": {
                    "operator_id": "OP-WH-415",
                    "role": "COLDCHAIN_CLERK",
                    "primary_suite": "D_WAREHOUSE",
                    "max_tier": 1,
                },
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(all(h["suite_clearance"] == "D_WAREHOUSE" for h in resp["hits"]))

        c_code, c_err = self._request_json(
            "POST",
            "/api/sops/promote",
            {"rev_id": "SOP-STER-201-v2", "expected_lock_seq": 77, "new_state": "RETIRED"},
        )
        self.assertEqual(c_code, 409)
        self.assertEqual(c_err["reason_code"], "CAS_CONFLICT")

    def test_cli_demo_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "demo")
        self.assertTrue(data["turn_1"]["grounded_pass"])
        self.assertTrue(data["turn_2"]["grounded_pass"])

    def test_cli_degraded_reports_all_protections(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["degraded"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "degraded")
        self.assertFalse(data["cross_suite_and_retired"]["grounded_pass"])
        self.assertIn("CAS conflict", data["cas_conflict_detected"])
        self.assertIn("overlap", data["interval_overlap_detected"])

    def test_cli_verify_turn_and_ingest_sop(self) -> None:
        sop_file = Path(self.tmpdir.name) / "extra_sop.json"
        sop_file.write_text(
            json.dumps(
                {
                    "rev_id": "SOP-TEST-999-v1",
                    "doc_family": "SOP-TEST-999",
                    "version_num": 1,
                    "prev_rev_id": None,
                    "lifecycle_state": "EFFECTIVE",
                    "effective_from": "2026-01-01T00:00:00Z",
                    "retired_at": None,
                    "suite_clearance": "D_WAREHOUSE",
                    "security_tier": 1,
                    "title": "Cold chain check",
                    "body_text": "1. 冷链成品库双探头连续超温须立即锁库调查。",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        cli_db = Path(self.tmpdir.name) / "cli_run.sqlite"
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            rc1 = cli_main(["ingest-sop", "--db-path", str(cli_db), "--file", str(sop_file)])
        self.assertEqual(rc1, 0)
        self.assertEqual(json.loads(buf1.getvalue())["ingested"][0]["rev_id"], "SOP-TEST-999-v1")

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(
                [
                    "verify-turn",
                    "--db-path",
                    str(cli_db),
                    "--suite",
                    "D_WAREHOUSE",
                    "--tier",
                    "1",
                    "--query",
                    "冷链成品库双探头连续超温",
                    "--claim",
                    "冷链成品库双探头连续超温须立即锁库调查。",
                ]
            )
        self.assertEqual(rc2, 0)
        self.assertTrue(json.loads(buf2.getvalue())["report"]["grounded_pass"])


if __name__ == "__main__":
    unittest.main()
