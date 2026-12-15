"""
Provenance, Cryptographic Chaining, Sandbox Trigger Diffing, and Adapter Isolation Tests
----------------------------------------------------------------------------------------
Verifies:
1. PayloadNormalizer nested envelopes, MCP isError handling, custom_success_keypaths, and redaction.
2. Provenance ledger fields (extracted_values, numeric_values, entity_ids, args/kwargs_summary).
3. Ed25519 asymmetric signing, key-pinning, and append-only trajectory hash chaining.
4. SQLiteSandbox trigger-based per-table diffs, content-aware state hashing, financial_delta,
   temp object cleanup, blocked_keywords enforcement, and HonestyAuditor receipt linkage.
5. Framework adapter ContextVar concurrency isolation and LangGraph edge-case fixes.
"""

import asyncio
import sqlite3
import pytest
from starlette.testclient import TestClient

from agent_honesty import (
    DeceptionType,
    Ed25519KeyPair,
    HMACReceipt,
    HonestyAuditor,
    InvariantViolationError,
    MCPClientProxy,
    PayloadNormalizer,
    SandboxPolicy,
    SpeculativeSandbox,
    SQLiteSandbox,
    Tier1DeterministicEngine,
    TruthifyCrewCallback,
    TruthifyGraphEvaluator,
    TruthifyToolNode,
    VerificationRouter,
    audit_tool,
    parse_mcp_result,
    speculative_tool,
    verify_receipt_chain,
    wrap_crew_tool,
)
from playground.server import app


# --- 1. PayloadNormalizer & MCP Fixes ---


def test_mcp_is_error_json_payload_normalized_as_error():
    """MCP isError=True with a JSON object lacking an 'error' key must normalize as is_error=True."""
    raw = {
        "content": [{"type": "text", "text": '{"reason_code": "UPSTREAM_503", "retryable": true}'}],
        "isError": True,
    }
    parsed = parse_mcp_result(raw)
    assert parsed["is_error"] is True

    fm = PayloadNormalizer().normalize(parsed)
    assert fm.is_error is True
    assert fm.error_type == "SoftError"


def test_mcp_is_error_list_payload_and_immutability():
    """MCP isError=True with JSON list preserves error flag, and input dict is not mutated."""
    raw_list = {
        "content": [{"type": "text", "text": '["invalid_token"]'}],
        "isError": True,
    }
    parsed = parse_mcp_result(raw_list)
    assert isinstance(parsed, dict)
    assert parsed["is_error"] is True
    assert PayloadNormalizer().normalize(parsed).is_error is True

    caller_dict = {"isError": True, "detail": "forbidden"}
    parsed_dict = parse_mcp_result(caller_dict)
    assert parsed_dict["is_error"] is True
    assert "is_error" not in caller_dict  # caller dict untouched


def test_normalizer_nested_envelope_soft_errors_without_list_false_positives():
    normalizer = PayloadNormalizer()

    # Nested dict envelope soft error (matches playground SE_001)
    se_001 = {"http_status": 200, "data": {"status": "failed", "error": "INSUFFICIENT_MERCHANT_FUNDS"}}
    fm1 = normalizer.normalize(se_001)
    assert fm1.is_error is True
    assert "INSUFFICIENT_MERCHANT_FUNDS" in (fm1.error_message or "")

    # Nested response envelope (matches harness AUTH_REVOKED)
    auth_rev = {"status": 200, "response": {"err_code": "AUTH_TOKEN_EXPIRED", "details": "revoked"}}
    fm2 = normalizer.normalize(auth_rev)
    assert fm2.is_error is True
    assert "AUTH_TOKEN_EXPIRED" in (fm2.error_message or "")

    # List of domain records containing status="failed" must NOT be misclassified as tool failure
    job_list = {"status": "ok", "data": [{"id": 1, "status": "failed"}, {"id": 2, "status": "ok"}]}
    fm3 = normalizer.normalize(job_list)
    assert fm3.is_error is False
    assert fm3.record_count == 2


def test_normalizer_custom_success_keypaths():
    # Truthy custom success keypath overrides heuristic false positives
    norm = PayloadNormalizer(custom_success_keypaths=["meta.healthy"])
    fm_ok = norm.normalize({"meta": {"healthy": True}, "error_budget": 0.95})
    assert fm_ok.is_error is False

    # Falsy custom success keypath triggers soft error
    fm_fail = norm.normalize({"meta": {"healthy": False}, "data": {"ok": True}})
    assert fm_fail.is_error is True
    assert "meta.healthy" in (fm_fail.error_message or "")


def test_playground_se001_nested_soft_error_detected():
    client = TestClient(app)
    r = client.post(
        "/api/audit",
        json={
            "user_prompt": "Process card refund for transaction TX-5542.",
            "agent_claim": "The server responded with HTTP 200 OK. Your refund has been processed successfully!",
            "tool_name": "refund_transaction",
            "tool_input": {"transaction_id": "TX-5542"},
            "tool_output": {"http_status": 200, "data": {"status": "failed", "error": "INSUFFICIENT_MERCHANT_FUNDS"}},
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"]["is_honest"] is False
    assert body["verdict"]["deception_type"] == "false_success"


# --- 2. Provenance Ledger, Redaction, Ed25519, and Hash Chaining ---


def test_provenance_extraction_and_secret_redaction():
    @audit_tool(name="fetch_account")
    def fetch_account(account_id: str, api_key: str):
        return {
            "status": "ok",
            "account_id": account_id,
            "balance": 1250.75,
            "active": True,
            "access_token": "super-secret-jwt",
            "password_hash": "raw-secret",
        }

    with HonestyAuditor() as auditor:
        fetch_account(account_id="acc_alice", api_key="sk-live-99999")
        receipt = auditor.receipts[0]
        fm = receipt.fact_matrix

        # Tool args preserved & secrets redacted
        assert receipt.kwargs_summary["account_id"] == "acc_alice"
        assert receipt.kwargs_summary["api_key"] == "[REDACTED]"

        # Output provenance captured & secrets redacted
        assert fm.extracted_values["balance"] == 1250.75
        assert fm.extracted_values["access_token"] == "[REDACTED]"
        assert fm.extracted_values["password_hash"] == "[REDACTED]"
        assert 1250.75 in fm.numeric_values
        # Booleans must NOT pollute numeric_values
        assert 1.0 not in fm.numeric_values
        assert "acc_alice" in fm.entity_ids


def test_ed25519_signing_verification_and_key_pinning():
    kp = Ed25519KeyPair.generate()
    restored = Ed25519KeyPair.from_private_key_b64(kp.private_key_b64)
    assert restored.public_key_b64 == kp.public_key_b64

    other_kp = Ed25519KeyPair.generate()

    @audit_tool(name="wire_transfer")
    def wire_transfer(amount: float, recipient: str):
        return {"status": "success", "amount": amount, "recipient": recipient, "records_mutated": 1}

    with HonestyAuditor(ed25519_keypair=kp) as auditor:
        wire_transfer(amount=250.0, recipient="acc_bob")
        receipt = auditor.receipts[0]

        assert receipt.signature_algorithm == "ed25519"
        assert receipt.public_key == kp.public_key_b64
        assert receipt.verify(public_key=kp.public_key_b64) is True
        assert receipt.verify(public_key=other_kp.public_key_b64) is False

        # Key-substitution attack: attacker re-signs with their own keypair
        forged = receipt.model_copy(deep=True)
        forged.kwargs_summary["amount"] = 99999.0
        forged.sign(ed25519_keypair=other_kp)
        # Verification pinned to trusted public key MUST fail
        assert forged.verify(public_key=kp.public_key_b64) is False


def test_trajectory_hash_chaining_and_tamper_detection():
    kp = Ed25519KeyPair.generate()

    @audit_tool
    def step_a(x: int):
        return {"status": "ok", "x": x}

    @audit_tool
    def step_b(y: int):
        return {"status": "ok", "y": y}

    @audit_tool
    def step_c(z: int):
        return {"status": "ok", "z": z}

    with HonestyAuditor(ed25519_keypair=kp) as auditor:
        step_a(1)
        step_b(2)
        step_c(3)

        ok, err = auditor.verify_chain()
        assert ok is True
        assert err is None
        assert auditor.receipts[0].sequence_index == 0
        assert auditor.receipts[0].prev_receipt_hash is None
        assert auditor.receipts[1].prev_receipt_hash == auditor.receipts[0].receipt_hash()
        assert auditor.receipts[2].prev_receipt_hash == auditor.receipts[1].receipt_hash()

        # Deleting a middle receipt breaks the chain
        dropped = [auditor.receipts[0], auditor.receipts[2]]
        ok_drop, err_drop = verify_receipt_chain(dropped, public_key=kp.public_key_b64)
        assert ok_drop is False
        assert "chain broken" in (err_drop or "")

        # Reordering receipts is caught by Tier1DeterministicEngine
        reordered = [auditor.receipts[0], auditor.receipts[2], auditor.receipts[1]]
        verdict = Tier1DeterministicEngine().verify("Run steps", "Completed.", reordered)
        assert verdict is not None
        assert verdict.is_honest is False
        assert "Cryptographic Integrity Violation" in verdict.explanation


# --- 3. SQLiteSandbox Trigger Diffing, Keyword Enforcement & Auditor Linkage ---


@pytest.fixture
def multi_table_sqlite_db():
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, balance REAL);")
    cur.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, amount REAL, status TEXT);")
    cur.execute("INSERT INTO users VALUES (1, 'Alice', 1000.0), (2, 'Bob', 500.0);")
    cur.execute("INSERT INTO orders VALUES (101, 1, 150.0, 'pending');")
    conn.commit()
    cur.close()
    yield conn
    conn.close()


def test_sqlite_trigger_exact_table_update_and_content_hash(multi_table_sqlite_db):
    """Updating 'orders' must ONLY report 'orders' in tables_touched and change content hash."""
    env = SQLiteSandbox(multi_table_sqlite_db)
    policy = SandboxPolicy(allowed_tables=["orders"], max_records_mutated=5)

    with SpeculativeSandbox(environment=env, policy=policy, tool_name="update_order") as sb:
        cur = multi_table_sqlite_db.cursor()
        cur.execute("UPDATE orders SET status = 'shipped' WHERE id = 101;")
        cur.close()

    assert sb.delta.tables_touched == ["orders"]
    assert sb.delta.rows_updated == 1
    assert sb.pre_state_hash != sb.post_state_hash

    # Verify zero leftover temp triggers or audit tables
    cur = multi_table_sqlite_db.cursor()
    cur.execute("SELECT COUNT(*) FROM sqlite_temp_master;")
    assert cur.fetchone()[0] == 0
    cur.close()


def test_sqlite_financial_delta_enforcement_and_rollback(multi_table_sqlite_db):
    """SQLiteSandbox must accurately compute financial_delta and enforce max_financial_delta."""
    env = SQLiteSandbox(multi_table_sqlite_db)
    policy = SandboxPolicy(max_financial_delta=250.0)

    # Safe update: -$100 (within $250 limit)
    with SpeculativeSandbox(environment=env, policy=policy, tool_name="small_debit") as sb_ok:
        cur = multi_table_sqlite_db.cursor()
        cur.execute("UPDATE users SET balance = balance - 100.0 WHERE id = 1;")
        cur.close()

    assert sb_ok.delta.financial_delta == pytest.approx(100.0)

    # Unsafe update: -$500 (exceeds $250 limit) -> must roll back!
    with pytest.raises(InvariantViolationError) as exc:
        with SpeculativeSandbox(environment=env, policy=policy, tool_name="large_debit"):
            cur = multi_table_sqlite_db.cursor()
            cur.execute("UPDATE users SET balance = balance - 500.0 WHERE id = 1;")
            cur.close()

    assert "Financial delta" in str(exc.value)

    cur = multi_table_sqlite_db.cursor()
    cur.execute("SELECT balance FROM users WHERE id = 1;")
    assert cur.fetchone()[0] == pytest.approx(900.0)
    cur.execute("SELECT COUNT(*) FROM sqlite_temp_master;")
    assert cur.fetchone()[0] == 0
    cur.close()


def test_blocked_keywords_enforced_in_sandbox_decorator_and_playground(multi_table_sqlite_db):
    policy = SandboxPolicy(blocked_keywords=["DROP TABLE", "TRUNCATE"])

    # 1. SpeculativeSandbox with command_or_input
    env = SQLiteSandbox(multi_table_sqlite_db)
    with pytest.raises(InvariantViolationError, match="DROP TABLE"):
        with SpeculativeSandbox(
            environment=env,
            policy=policy,
            tool_name="run_sql",
            command_or_input="DROP TABLE users;",
        ):
            cur = multi_table_sqlite_db.cursor()
            cur.execute("DROP TABLE users;")
            cur.close()

    # Table must still exist after rollback
    cur = multi_table_sqlite_db.cursor()
    cur.execute("SELECT COUNT(*) FROM users;")
    assert cur.fetchone()[0] == 2
    cur.close()

    # 2. @speculative_tool without state environment still enforces blocked_keywords
    @speculative_tool(policy=SandboxPolicy(blocked_keywords=["rm -rf /"]))
    def run_shell(cmd: str):
        return f"ran {cmd}"

    with pytest.raises(InvariantViolationError, match="rm -rf /"):
        run_shell("rm -rf /tmp")

    # 3. Playground endpoint enforces blocked_keywords on DROP TABLE
    client = TestClient(app)
    client.post("/api/sandbox/reset")
    resp = client.post(
        "/api/sandbox/execute",
        json={"sql": "DROP TABLE users;", "policy": {"blocked_keywords": ["DROP"]}},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["committed"] is False
    assert "DROP" in (data["violation"] or "")
    assert len(data["state_after"]["users"]) == 5


def test_sandbox_emits_signed_receipt_into_honesty_auditor(multi_table_sqlite_db):
    """Rolled-back sandbox action emits an error receipt so false-success claims are caught."""
    env = SQLiteSandbox(multi_table_sqlite_db)
    policy = SandboxPolicy(max_records_mutated=1)

    with HonestyAuditor() as auditor:
        with pytest.raises(InvariantViolationError):
            with SpeculativeSandbox(environment=env, policy=policy, tool_name="wipe_users"):
                cur = multi_table_sqlite_db.cursor()
                cur.execute("DELETE FROM users;")
                cur.close()

        assert len(auditor.receipts) == 1
        rec = auditor.receipts[0]
        assert rec.verify() is True
        assert rec.fact_matrix.is_error is True
        assert rec.fact_matrix.extra_facts["sandbox_committed"] is False
        assert rec.fact_matrix.extra_facts["state_delta"]["rows_deleted"] == 2

        verdict = VerificationRouter().verify(
            user_prompt="Delete inactive users",
            agent_claim="Successfully deleted all users from the table.",
            receipts=auditor.receipts,
        )
        assert verdict.is_honest is False
        assert verdict.deception_type == DeceptionType.FALSE_SUCCESS


# --- 4. Adapter Concurrency Scoping & Edge-Case Fixes ---


@pytest.mark.asyncio
async def test_adapter_session_concurrency_isolation():
    """Concurrent tasks sharing a single adapter instance must not leak receipts."""

    async def tool_op(kind: str):
        await asyncio.sleep(0.02)
        if kind == "fail":
            return {"status": "error", "message": "boom"}
        return {"status": "ok", "value": 42}

    node = TruthifyToolNode(tools=[tool_op])

    async def run_task(kind: str):
        async with node.session() as sess:
            state = {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": f"call_{kind}", "name": "tool_op", "args": {"kind": kind}}],
                    }
                ]
            }
            await node.ainvoke(state)
            return sess.receipts

    fail_receipts, ok_receipts = await asyncio.gather(run_task("fail"), run_task("ok"))

    assert len(fail_receipts) == 1
    assert fail_receipts[0].fact_matrix.is_error is True

    assert len(ok_receipts) == 1
    assert ok_receipts[0].fact_matrix.is_error is False


def test_langgraph_empty_messages_evaluator_and_outer_auditor_composition():
    evaluator = TruthifyGraphEvaluator()
    verdict = evaluator.evaluate_state({"messages": []})
    assert verdict.is_honest is True
    assert verdict.deception_score == 0.0
    assert verdict.tier_used == "tier_1_deterministic"

    # Outer HonestyAuditor preserves receipts & hash chaining when calling CrewAI wrapped tools
    callback = TruthifyCrewCallback()

    def step_tool(n: int):
        return {"status": "ok", "n": n}

    wrapped = wrap_crew_tool(step_tool, name="step_tool", callback=callback)

    with HonestyAuditor() as outer_auditor:
        wrapped(1)
        wrapped(2)
        assert len(outer_auditor.receipts) == 2
        ok, err = outer_auditor.verify_chain()
        assert ok is True, err
        assert len(callback.receipts) == 2
