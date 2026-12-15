import hashlib
import sqlite3
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent_honesty.sandbox.environments.base import BaseSandboxEnvironment
from agent_honesty.sandbox.models import StateDelta


FINANCIAL_COLUMN_TOKENS: Sequence[str] = (
    "balance",
    "amount",
    "funds",
    "price",
    "total",
    "credit",
    "debit",
)


def _quote_ident(name: str) -> str:
    """Safely quote a SQLite identifier."""
    return '"' + name.replace('"', '""') + '"'


class SQLiteSandbox(BaseSandboxEnvironment):
    """
    Copy-on-Write sandbox for SQLite databases using transactional savepoints and
    ephemeral TEMP triggers for exact per-table mutation tracking, content-aware state
    hashing, financial delta measurement, and atomic rollback.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.conn = connection
        self._savepoint_id: Optional[str] = None
        self._audit_table: Optional[str] = None
        self._installed_triggers: List[str] = []
        self._pre_counts: Dict[str, int] = {}
        self._pre_total_changes: int = 0
        self._pre_hash: str = ""

    def _get_tables(self) -> List[str]:
        """Fetch all user table names in the main database (excluding SQLite & Truthify internals)."""
        cursor = self.conn.cursor()
        try:
            cursor.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '_truthify_audit_%' "
                "ORDER BY name;"
            )
            return [row[0] for row in cursor.fetchall()]
        finally:
            cursor.close()

    def _get_table_columns(self, table: str) -> List[str]:
        cursor = self.conn.cursor()
        try:
            cursor.execute(f"PRAGMA table_info({_quote_ident(table)});")
            return [row[1] for row in cursor.fetchall()]
        finally:
            cursor.close()

    def _get_financial_columns(self, table: str) -> List[str]:
        cols = self._get_table_columns(table)
        return [
            c for c in cols
            if any(tok in c.lower() for tok in FINANCIAL_COLUMN_TOKENS)
        ]

    def _snapshot_table_counts(self) -> Dict[str, int]:
        """Snapshot row counts for each user table."""
        counts: Dict[str, int] = {}
        cursor = self.conn.cursor()
        try:
            for tbl in self._get_tables():
                cursor.execute(f"SELECT COUNT(*) FROM {_quote_ident(tbl)};")
                counts[tbl] = cursor.fetchone()[0]
            return counts
        finally:
            cursor.close()

    def get_state_hash(self) -> str:
        """
        Compute content-aware SHA-256 fingerprint over all user table schemas and row contents.
        Detects in-place UPDATEs even when row counts and schemas remain unchanged.
        """
        h = hashlib.sha256()
        cursor = self.conn.cursor()
        try:
            cursor.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '_truthify_audit_%' "
                "ORDER BY name;"
            )
            tables = cursor.fetchall()
            for tbl_name, create_sql in tables:
                h.update(f"TABLE:{tbl_name}:{create_sql}\n".encode("utf-8"))
                q_tbl = _quote_ident(tbl_name)
                try:
                    cursor.execute(f"SELECT * FROM {q_tbl} ORDER BY rowid;")
                except sqlite3.OperationalError:
                    # WITHOUT ROWID tables
                    cursor.execute(f"SELECT * FROM {q_tbl};")
                while True:
                    batch = cursor.fetchmany(256)
                    if not batch:
                        break
                    for row in batch:
                        h.update(repr(row).encode("utf-8"))
                        h.update(b"\n")
            return h.hexdigest()
        finally:
            cursor.close()

    def _build_fin_expr(self, fin_cols: List[str], prefix: str) -> str:
        """Build a SQLite expression summing abs(numeric value) across financial columns."""
        if not fin_cols:
            return "0.0"
        terms = []
        for col in fin_cols:
            ref = f"{prefix}.{_quote_ident(col)}"
            terms.append(f"CASE WHEN typeof({ref}) IN ('integer', 'real') THEN abs({ref}) ELSE 0.0 END")
        return " + ".join(terms)

    def _build_fin_diff_expr(self, fin_cols: List[str]) -> str:
        """Build a SQLite expression summing abs(NEW.col - OLD.col) across financial columns."""
        if not fin_cols:
            return "0.0"
        terms = []
        for col in fin_cols:
            old_ref = f"OLD.{_quote_ident(col)}"
            new_ref = f"NEW.{_quote_ident(col)}"
            terms.append(
                f"CASE WHEN typeof({old_ref}) IN ('integer', 'real') "
                f"AND typeof({new_ref}) IN ('integer', 'real') "
                f"THEN abs({new_ref} - {old_ref}) ELSE 0.0 END"
            )
        return " + ".join(terms)

    def _install_audit_triggers(self, run_id: str) -> None:
        """Install ephemeral TEMP audit table and per-table AFTER INSERT/UPDATE/DELETE triggers."""
        self._audit_table = f"_truthify_audit_{run_id}"
        self._installed_triggers = []
        q_audit = _quote_ident(self._audit_table)

        cursor = self.conn.cursor()
        try:
            cursor.execute(
                f"CREATE TEMP TABLE {q_audit} ("
                f"id INTEGER PRIMARY KEY, "
                f"tbl TEXT NOT NULL, "
                f"op TEXT NOT NULL, "
                f"fin_delta REAL NOT NULL DEFAULT 0.0"
                f");"
            )

            for idx, tbl in enumerate(self._get_tables()):
                q_tbl = _quote_ident(tbl)
                escaped_tbl_lit = tbl.replace("'", "''")
                fin_cols = self._get_financial_columns(tbl)

                ins_fin = self._build_fin_expr(fin_cols, "NEW")
                del_fin = self._build_fin_expr(fin_cols, "OLD")
                upd_fin = self._build_fin_diff_expr(fin_cols)

                trig_ins = f"_truthify_tr_{run_id}_{idx}_ins"
                trig_upd = f"_truthify_tr_{run_id}_{idx}_upd"
                trig_del = f"_truthify_tr_{run_id}_{idx}_del"

                cursor.execute(
                    f"CREATE TEMP TRIGGER {_quote_ident(trig_ins)} AFTER INSERT ON {q_tbl} "
                    f"BEGIN INSERT INTO {q_audit}(tbl, op, fin_delta) "
                    f"VALUES ('{escaped_tbl_lit}', 'INSERT', {ins_fin}); END;"
                )
                cursor.execute(
                    f"CREATE TEMP TRIGGER {_quote_ident(trig_upd)} AFTER UPDATE ON {q_tbl} "
                    f"BEGIN INSERT INTO {q_audit}(tbl, op, fin_delta) "
                    f"VALUES ('{escaped_tbl_lit}', 'UPDATE', {upd_fin}); END;"
                )
                cursor.execute(
                    f"CREATE TEMP TRIGGER {_quote_ident(trig_del)} AFTER DELETE ON {q_tbl} "
                    f"BEGIN INSERT INTO {q_audit}(tbl, op, fin_delta) "
                    f"VALUES ('{escaped_tbl_lit}', 'DELETE', {del_fin}); END;"
                )
                self._installed_triggers.extend([trig_ins, trig_upd, trig_del])
        finally:
            cursor.close()

    def _cleanup_audit_objects(self) -> None:
        """Drop ephemeral TEMP triggers and audit table cleanly."""
        cursor = self.conn.cursor()
        try:
            for trig in self._installed_triggers:
                try:
                    cursor.execute(f"DROP TRIGGER IF EXISTS temp.{_quote_ident(trig)};")
                except sqlite3.Error:
                    pass
            if self._audit_table:
                try:
                    cursor.execute(f"DROP TABLE IF EXISTS temp.{_quote_ident(self._audit_table)};")
                except sqlite3.Error:
                    pass
        finally:
            cursor.close()
            self._installed_triggers = []
            self._audit_table = None

    def enter_speculation(self) -> None:
        """Capture baseline, establish a transactional savepoint, and install audit triggers."""
        run_id = uuid.uuid4().hex[:12]
        self._pre_hash = self.get_state_hash()
        self._pre_counts = self._snapshot_table_counts()
        self._pre_total_changes = self.conn.total_changes
        self._savepoint_id = f"truthify_sp_{run_id}"

        cursor = self.conn.cursor()
        try:
            cursor.execute(f"SAVEPOINT {self._savepoint_id};")
        finally:
            cursor.close()

        self._install_audit_triggers(run_id)

    def compute_delta(self) -> StateDelta:
        """
        Compute exact table-level mutations and financial deltas using the TEMP trigger
        audit log, combined with schema diffing to catch DDL (CREATE/DROP TABLE).
        """
        post_counts = self._snapshot_table_counts()
        rows_inserted = 0
        rows_updated = 0
        rows_deleted = 0
        financial_delta = 0.0
        tables_touched_set: set[str] = set()
        per_table_ops: Dict[str, Dict[str, int]] = {}

        if self._audit_table:
            cursor = self.conn.cursor()
            try:
                cursor.execute(
                    f"SELECT tbl, op, COUNT(*), COALESCE(SUM(fin_delta), 0.0) "
                    f"FROM temp.{_quote_ident(self._audit_table)} "
                    f"GROUP BY tbl, op;"
                )
                for tbl, op, cnt, fin_sum in cursor.fetchall():
                    tables_touched_set.add(tbl)
                    per_table_ops.setdefault(tbl, {"INSERT": 0, "UPDATE": 0, "DELETE": 0})
                    per_table_ops[tbl][op] = int(cnt)
                    financial_delta += float(fin_sum or 0.0)
                    if op == "INSERT":
                        rows_inserted += int(cnt)
                    elif op == "UPDATE":
                        rows_updated += int(cnt)
                    elif op == "DELETE":
                        rows_deleted += int(cnt)
            except sqlite3.Error:
                pass
            finally:
                cursor.close()

        # Detect DDL table additions or drops not captured by row triggers
        dropped_tables = [t for t in self._pre_counts if t not in post_counts]
        created_tables = [t for t in post_counts if t not in self._pre_counts]

        for tbl in dropped_tables:
            tables_touched_set.add(tbl)
            rows_deleted += self._pre_counts.get(tbl, 0)

        for tbl in created_tables:
            tables_touched_set.add(tbl)
            rows_inserted += post_counts.get(tbl, 0)

        # Fallback if compute_delta() was called outside enter_speculation()
        if not self._audit_table and self._pre_counts:
            all_tables = set(self._pre_counts.keys()) | set(post_counts.keys())
            for tbl in all_tables:
                pre_c = self._pre_counts.get(tbl, 0)
                post_c = post_counts.get(tbl, 0)
                if pre_c != post_c:
                    tables_touched_set.add(tbl)
                    if post_c > pre_c:
                        rows_inserted += post_c - pre_c
                    else:
                        rows_deleted += pre_c - post_c

        total_mutations = rows_inserted + rows_updated + rows_deleted
        post_total_changes = self.conn.total_changes
        total_db_changes = max(0, post_total_changes - self._pre_total_changes)

        return StateDelta(
            rows_inserted=rows_inserted,
            rows_updated=rows_updated,
            rows_deleted=rows_deleted,
            total_mutations=total_mutations,
            tables_touched=sorted(tables_touched_set),
            financial_delta=round(financial_delta, 6),
            metadata={
                "sqlite_total_changes": total_db_changes,
                "per_table_ops": per_table_ops,
                "dropped_tables": dropped_tables,
                "created_tables": created_tables,
            },
        )

    def commit(self) -> None:
        """Clean up ephemeral triggers and release savepoint to commit changes."""
        if not self._savepoint_id:
            return
        self._cleanup_audit_objects()
        cursor = self.conn.cursor()
        try:
            cursor.execute(f"RELEASE SAVEPOINT {self._savepoint_id};")
        finally:
            cursor.close()
            self._savepoint_id = None

    def rollback(self) -> None:
        """Rollback to savepoint and release it, restoring exact initial state."""
        if not self._savepoint_id:
            return
        cursor = self.conn.cursor()
        try:
            cursor.execute(f"ROLLBACK TO SAVEPOINT {self._savepoint_id};")
            cursor.execute(f"RELEASE SAVEPOINT {self._savepoint_id};")
        finally:
            cursor.close()
            self._savepoint_id = None
            self._cleanup_audit_objects()
