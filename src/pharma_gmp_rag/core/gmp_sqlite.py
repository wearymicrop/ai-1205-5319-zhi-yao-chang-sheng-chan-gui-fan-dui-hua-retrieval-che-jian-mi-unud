"""SQLite WAL ledger storage for SOP revision chains, clauses, and QA audit records."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class LedgerStorageError(RuntimeError):
    """Raised when an invalid persistence operation is requested."""


class OptimisticRevisionConflict(LedgerStorageError):
    """Raised when CAS lock_seq fails during concurrent SOP revision update."""


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 with trailing Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_checksum(payload: Any) -> str:
    """Compute stable SHA-256 hex checksum over canonical JSON."""
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sop_revisions (
    rev_id TEXT PRIMARY KEY,
    doc_family TEXT NOT NULL,
    version_num INTEGER NOT NULL,
    prev_rev_id TEXT,
    lifecycle_state TEXT NOT NULL,
    effective_from TEXT NOT NULL,
    retired_at TEXT,
    suite_clearance TEXT NOT NULL,
    security_tier INTEGER NOT NULL,
    lock_seq INTEGER NOT NULL DEFAULT 1,
    title TEXT NOT NULL,
    body_text TEXT NOT NULL,
    checksum TEXT NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sop_family_state
    ON sop_revisions (doc_family, lifecycle_state);

CREATE INDEX IF NOT EXISTS idx_sop_suite
    ON sop_revisions (suite_clearance, security_tier);

CREATE TABLE IF NOT EXISTS sop_clauses (
    clause_id TEXT PRIMARY KEY,
    rev_id TEXT NOT NULL,
    seq_no INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    clause_text TEXT NOT NULL,
    sparse_tf_json TEXT NOT NULL,
    dense_vec_json TEXT NOT NULL,
    FOREIGN KEY (rev_id) REFERENCES sop_revisions (rev_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_clauses_rev
    ON sop_clauses (rev_id, seq_no);

CREATE TABLE IF NOT EXISTS qa_audit_records (
    audit_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    turn_idx INTEGER NOT NULL,
    operator_id TEXT NOT NULL,
    suite_code TEXT NOT NULL,
    query_ts TEXT NOT NULL,
    rewritten_query TEXT NOT NULL,
    grounded_pass INTEGER NOT NULL,
    blocked_count INTEGER NOT NULL,
    report_json TEXT NOT NULL,
    recorded_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS wal_events (
    event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    emitted_utc TEXT NOT NULL
);
"""


class GmpLedgerStore:
    """Thread-safe SQLite WAL store backing SOP chains, pre-filtered clauses, and audit logs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire RLock and open an atomic SQLite IMMEDIATE transaction."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        """Open a read connection guarded by the instance lock."""
        with self._lock:
            conn = self._connect()
            try:
                yield conn
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(_SCHEMA_SQL)
            finally:
                conn.close()

    def append_wal_event(
        self,
        conn: sqlite3.Connection,
        event_type: str,
        entity_id: str,
        payload: dict[str, Any],
    ) -> int:
        """Append a structured WAL propagation event inside an open transaction."""
        cur = conn.execute(
            """
            INSERT INTO wal_events (event_type, entity_id, payload_json, emitted_utc)
            VALUES (?, ?, ?, ?)
            """,
            (event_type, entity_id, json.dumps(payload, ensure_ascii=False, sort_keys=True), utc_now_iso()),
        )
        return int(cur.lastrowid)

    def upsert_revision(
        self,
        revision: dict[str, Any],
        clauses: list[dict[str, Any]],
    ) -> int:
        """Insert a new SOP revision and its indexed clauses atomically."""
        now = utc_now_iso()
        checksum = canonical_checksum(
            {
                "rev_id": revision["rev_id"],
                "doc_family": revision["doc_family"],
                "version_num": revision["version_num"],
                "effective_from": revision["effective_from"],
                "retired_at": revision.get("retired_at"),
                "suite_clearance": revision["suite_clearance"],
                "security_tier": revision["security_tier"],
                "body_text": revision["body_text"],
            }
        )
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT lock_seq FROM sop_revisions WHERE rev_id = ?",
                (revision["rev_id"],),
            ).fetchone()
            if existing is not None:
                raise LedgerStorageError(f"SOP revision already exists: {revision['rev_id']}")
            conn.execute(
                """
                INSERT INTO sop_revisions (
                    rev_id, doc_family, version_num, prev_rev_id, lifecycle_state,
                    effective_from, retired_at, suite_clearance, security_tier,
                    lock_seq, title, body_text, checksum, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    revision["rev_id"],
                    revision["doc_family"],
                    int(revision["version_num"]),
                    revision.get("prev_rev_id"),
                    revision["lifecycle_state"],
                    revision["effective_from"],
                    revision.get("retired_at"),
                    revision["suite_clearance"],
                    int(revision["security_tier"]),
                    int(revision.get("lock_seq", 1)),
                    revision["title"],
                    revision["body_text"],
                    checksum,
                    now,
                ),
            )
            for item in clauses:
                conn.execute(
                    """
                    INSERT INTO sop_clauses (
                        clause_id, rev_id, seq_no, char_start, char_end,
                        clause_text, sparse_tf_json, dense_vec_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["clause_id"],
                        revision["rev_id"],
                        int(item["seq_no"]),
                        int(item["char_start"]),
                        int(item["char_end"]),
                        item["clause_text"],
                        json.dumps(item["sparse_tf"], ensure_ascii=False, sort_keys=True),
                        json.dumps(item["dense_vec"]),
                    ),
                )
            seq = self.append_wal_event(
                conn,
                "SOP_REVISION_REGISTERED",
                revision["rev_id"],
                {
                    "doc_family": revision["doc_family"],
                    "lifecycle_state": revision["lifecycle_state"],
                    "suite_clearance": revision["suite_clearance"],
                    "clause_count": len(clauses),
                },
            )
            return seq

    def cas_transition_revision(
        self,
        rev_id: str,
        expected_lock_seq: int,
        new_state: str,
        retired_at: str | None = None,
        supersede_prev_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically update SOP lifecycle state using CAS lock_seq verification."""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM sop_revisions WHERE rev_id = ?",
                (rev_id,),
            ).fetchone()
            if row is None:
                raise LedgerStorageError(f"Unknown SOP revision: {rev_id}")
            if int(row["lock_seq"]) != int(expected_lock_seq):
                raise OptimisticRevisionConflict(
                    f"CAS conflict on {rev_id}: expected lock_seq={expected_lock_seq}, actual={row['lock_seq']}"
                )
            cur = conn.execute(
                """
                UPDATE sop_revisions
                SET lifecycle_state = ?,
                    retired_at = COALESCE(?, retired_at),
                    lock_seq = lock_seq + 1
                WHERE rev_id = ? AND lock_seq = ?
                """,
                (new_state, retired_at, rev_id, int(expected_lock_seq)),
            )
            if cur.rowcount == 0:
                raise OptimisticRevisionConflict(f"Concurrent modification detected on {rev_id}")
            if supersede_prev_id:
                conn.execute(
                    """
                    UPDATE sop_revisions
                    SET lifecycle_state = 'SUPERSEDED',
                        retired_at = COALESCE(retired_at, ?),
                        lock_seq = lock_seq + 1
                    WHERE rev_id = ? AND lifecycle_state = 'EFFECTIVE'
                    """,
                    (row["effective_from"], supersede_prev_id),
                )
            self.append_wal_event(
                conn,
                "SOP_LIFECYCLE_TRANSITION",
                rev_id,
                {
                    "from_state": row["lifecycle_state"],
                    "to_state": new_state,
                    "retired_at": retired_at,
                    "new_lock_seq": int(expected_lock_seq) + 1,
                },
            )
            updated = conn.execute("SELECT * FROM sop_revisions WHERE rev_id = ?", (rev_id,)).fetchone()
            return dict(updated)

    def fetch_revision(self, rev_id: str) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM sop_revisions WHERE rev_id = ?", (rev_id,)).fetchone()
            return dict(row) if row is not None else None

    def list_revisions(self, doc_family: str | None = None) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            if doc_family:
                rows = conn.execute(
                    "SELECT * FROM sop_revisions WHERE doc_family = ? ORDER BY version_num ASC, rev_id ASC",
                    (doc_family,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sop_revisions ORDER BY doc_family ASC, version_num ASC, rev_id ASC"
                ).fetchall()
            return [dict(r) for r in rows]

    def fetch_clauses_by_suites(
        self,
        allowed_suites: list[str],
        max_tier: int,
        tier_by_suite: dict[str, int] | None = None,
    ) -> list[dict[str, Any]]:
        """Pre-filter clauses at the storage boundary by suite clearance and tier.

        When ``tier_by_suite`` is supplied, each suite is bounded by its own
        effective ceiling (a delegation order may raise one suite above the
        operator's post tier without raising any other). The single-tier
        ``max_tier`` path is retained for backward compatibility and applies
        one global ceiling. The SQL never over-fetches beyond what the
        per-clause ACL predicate would subsequently permit.
        """
        if not allowed_suites:
            return []
        caps = tier_by_suite or {}
        clauses_sql: list[str] = []
        params: list[Any] = []
        for suite in allowed_suites:
            cap = int(caps.get(suite, max_tier)) if caps else int(max_tier)
            clauses_sql.append("(r.suite_clearance = ? AND r.security_tier <= ?)")
            params.extend([suite, cap])
        suite_predicate = " OR ".join(clauses_sql)
        sql = f"""
            SELECT
                c.clause_id, c.rev_id, c.seq_no, c.char_start, c.char_end,
                c.clause_text, c.sparse_tf_json, c.dense_vec_json,
                r.doc_family, r.version_num, r.lifecycle_state,
                r.effective_from, r.retired_at, r.suite_clearance, r.security_tier, r.title
            FROM sop_clauses c
            JOIN sop_revisions r ON c.rev_id = r.rev_id
            WHERE ({suite_predicate})
            ORDER BY c.clause_id ASC
        """
        with self.read_conn() as conn:
            rows = conn.execute(sql, params).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["sparse_tf"] = json.loads(item.pop("sparse_tf_json"))
                item["dense_vec"] = json.loads(item.pop("dense_vec_json"))
                result.append(item)
            return result

    def fetch_all_clauses(self) -> list[dict[str, Any]]:
        """Return all clauses joined with revision metadata (for shield diagnostics and auditing)."""
        sql = """
            SELECT
                c.clause_id, c.rev_id, c.seq_no, c.char_start, c.char_end,
                c.clause_text, c.sparse_tf_json, c.dense_vec_json,
                r.doc_family, r.version_num, r.lifecycle_state,
                r.effective_from, r.retired_at, r.suite_clearance, r.security_tier, r.title
            FROM sop_clauses c
            JOIN sop_revisions r ON c.rev_id = r.rev_id
            ORDER BY c.clause_id ASC
        """
        with self.read_conn() as conn:
            rows = conn.execute(sql).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["sparse_tf"] = json.loads(item.pop("sparse_tf_json"))
                item["dense_vec"] = json.loads(item.pop("dense_vec_json"))
                result.append(item)
            return result

    def corpus_chain_digest(self) -> str:
        """Compute deterministic digest over all revision states, lock_seqs, and suite ACLs."""
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT rev_id, lifecycle_state, effective_from, retired_at,
                       suite_clearance, security_tier, lock_seq, checksum
                FROM sop_revisions
                ORDER BY rev_id ASC
                """
            ).fetchall()
            return canonical_checksum([dict(r) for r in rows])

    def save_audit_record(self, record: dict[str, Any]) -> int:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO qa_audit_records (
                    audit_id, session_id, turn_idx, operator_id, suite_code,
                    query_ts, rewritten_query, grounded_pass, blocked_count,
                    report_json, recorded_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["audit_id"],
                    record["session_id"],
                    int(record["turn_idx"]),
                    record["operator_id"],
                    record["suite_code"],
                    record["query_ts"],
                    record["rewritten_query"],
                    1 if record["grounded_pass"] else 0,
                    int(record["blocked_count"]),
                    json.dumps(record["report"], ensure_ascii=False, sort_keys=True),
                    utc_now_iso(),
                ),
            )
            return self.append_wal_event(
                conn,
                "QA_AUDIT_COMMITTED",
                record["audit_id"],
                {
                    "session_id": record["session_id"],
                    "turn_idx": int(record["turn_idx"]),
                    "grounded_pass": bool(record["grounded_pass"]),
                    "blocked_count": int(record["blocked_count"]),
                },
            )

    def fetch_audit_record(self, audit_id: str) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM qa_audit_records WHERE audit_id = ?",
                (audit_id,),
            ).fetchone()
            if row is None:
                return None
            item = dict(row)
            item["report"] = json.loads(item.pop("report_json"))
            item["grounded_pass"] = bool(item["grounded_pass"])
            return item

    def list_wal_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM wal_events ORDER BY event_seq DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json"))
                out.append(d)
            return out
