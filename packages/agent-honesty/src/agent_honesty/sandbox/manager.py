import time
import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional

from agent_honesty.interceptors.tool_decorator import (
    ToolExecutionRecord,
    _serialize_arg,
    get_active_chain_context,
    get_current_audit_log,
    register_execution_record,
)
from agent_honesty.receipts.receipt import HMACReceipt
from agent_honesty.sandbox.environments.base import BaseSandboxEnvironment
from agent_honesty.sandbox.inspector import StateDeltaInspector
from agent_honesty.sandbox.models import (
    DryRunReceipt,
    InvariantViolationError,
    SandboxPolicy,
    SandboxVerdict,
    StateDelta,
)


class SpeculativeSandbox:
    """
    Context manager for orchestrating speculative execution against a sandbox environment.
    Guarantees atomic commit on success, keyword-blocklist & policy-invariant enforcement,
    instant rollback on violation or exception, and automatic signed receipt emission
    when running inside an active HonestyAuditor context.
    """

    def __init__(
        self,
        environment: BaseSandboxEnvironment,
        policy: Optional[SandboxPolicy] = None,
        tool_name: str = "speculative_action",
        auto_commit: bool = True,
        dry_run_only: bool = False,
        command_or_input: Optional[Any] = None,
    ) -> None:
        self.environment = environment
        self.policy = policy or SandboxPolicy()
        self.tool_name = tool_name
        self.auto_commit = auto_commit
        self.dry_run_only = dry_run_only
        self.command_or_input = command_or_input
        self._recorded_commands: List[Any] = []
        if command_or_input is not None:
            self._recorded_commands.append(command_or_input)

        self.pre_state_hash: str = ""
        self.post_state_hash: str = ""
        self.delta: StateDelta = StateDelta()
        self.verdict: Optional[SandboxVerdict] = None
        self.receipt: Optional[DryRunReceipt] = None
        self.execution_receipt: Optional[HMACReceipt] = None
        self._is_active: bool = False
        self._start_time: float = 0.0

    def record_command(self, command: Any) -> None:
        """Record an input command/query executed inside the sandbox for policy inspection."""
        if command is not None:
            self._recorded_commands.append(command)

    def _effective_command_input(self) -> Optional[Any]:
        if not self._recorded_commands:
            return None
        if len(self._recorded_commands) == 1:
            return self._recorded_commands[0]
        return "\n".join(str(c) for c in self._recorded_commands)

    def _emit_audit_receipt(
        self,
        *,
        status: str,
        committed: bool,
        error: Optional[str] = None,
        error_type: Optional[str] = None,
    ) -> None:
        """
        If an HonestyAuditor session is active, emit a signed, hash-chained execution receipt
        capturing the speculative sandbox verdict and state delta.
        """
        if get_current_audit_log() is None:
            return

        end_t = time.time()
        start_t = self._start_time or end_t
        duration_ms = (end_t - start_t) * 1000.0
        exec_id = str(uuid.uuid4())
        iso_ts = datetime.now(timezone.utc).isoformat()

        cmd_input = self._effective_command_input()
        serial_kwargs = {"command_or_input": _serialize_arg(cmd_input)} if cmd_input is not None else {}

        # Ground-truth payload reflects actual live effect (0 mutations if rolled back!)
        effective_mutated = self.delta.total_mutations if committed else 0
        result_payload = {
            "status": "success" if status == "success" else "error",
            "committed": committed,
            "records_mutated": effective_mutated,
            "tables_touched": self.delta.tables_touched,
            "financial_delta": self.delta.financial_delta,
        }

        extra_facts = {
            "sandbox_dry_run_id": self.receipt.receipt_id if self.receipt else None,
            "sandbox_committed": committed,
            "sandbox_is_safe": self.verdict.is_safe if self.verdict else (status == "success"),
            "sandbox_violations": self.verdict.violations if self.verdict else [],
            "pre_state_hash": self.pre_state_hash,
            "post_state_hash": self.post_state_hash,
            "state_delta": self.delta.model_dump(mode="json"),
        }

        seq_idx, prev_hash, eff_secret, eff_keypair = get_active_chain_context()
        signed = HMACReceipt.from_execution(
            execution_id=exec_id,
            tool_name=self.tool_name,
            args=[],
            kwargs=serial_kwargs,
            start_time=start_t,
            end_time=end_t,
            duration_ms=duration_ms,
            timestamp=iso_ts,
            status=status,
            result=None if status == "error" else result_payload,
            error=error,
            error_type=error_type,
            secret_key=eff_secret,
            ed25519_keypair=eff_keypair,
            sequence_index=seq_idx,
            prev_receipt_hash=prev_hash,
            extra_facts=extra_facts,
        )
        self.execution_receipt = signed

        record = ToolExecutionRecord(
            execution_id=exec_id,
            tool_name=self.tool_name,
            args=[],
            kwargs=serial_kwargs,
            start_time=start_t,
            end_time=end_t,
            duration_ms=duration_ms,
            timestamp=iso_ts,
            status=status,
            result=None if status == "error" else result_payload,
            error=error,
            error_type=error_type,
            receipt=signed,
        )
        register_execution_record(record)

    def __enter__(self) -> "SpeculativeSandbox":
        self._start_time = time.time()
        self.pre_state_hash = self.environment.get_state_hash()
        self.environment.enter_speculation()
        self._is_active = True
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if not self._is_active:
            return False

        try:
            if exc_type is not None:
                # An unhandled exception occurred in the block; rollback immediately
                self.environment.rollback()
                self._is_active = False
                self._emit_audit_receipt(
                    status="error",
                    committed=False,
                    error=str(exc_val) or exc_type.__name__,
                    error_type=exc_type.__name__,
                )
                return False

            # Compute mutations and evaluate against policy + recorded commands/inputs
            self.delta = self.environment.compute_delta()
            self.post_state_hash = self.environment.get_state_hash()
            self.verdict = StateDeltaInspector.evaluate(
                self.delta,
                self.policy,
                command_or_input=self._effective_command_input(),
            )

            # Build dry-run receipt
            self.receipt = DryRunReceipt(
                tool_name=self.tool_name,
                pre_state_hash=self.pre_state_hash,
                post_state_hash=self.post_state_hash,
                state_delta=self.delta,
                verdict=self.verdict,
                committed=False,
            )

            if not self.verdict.is_safe:
                self.environment.rollback()
                self._is_active = False
                self._emit_audit_receipt(
                    status="error",
                    committed=False,
                    error=self.verdict.explanation,
                    error_type="InvariantViolationError",
                )
                raise InvariantViolationError(
                    f"Speculative execution aborted: {self.verdict.explanation}",
                    verdict=self.verdict,
                    delta=self.delta,
                )

            if self.auto_commit and not self.dry_run_only:
                self.environment.commit()
                self.receipt.committed = True
            else:
                self.environment.rollback()

            self._is_active = False
            self._emit_audit_receipt(
                status="success",
                committed=self.receipt.committed,
            )
            return True
        finally:
            if self._is_active:
                self.environment.rollback()
                self._is_active = False

    async def __aenter__(self) -> "SpeculativeSandbox":
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if not self._is_active:
            return False

        try:
            if exc_type is not None:
                self.environment.rollback()
                self._is_active = False
                self._emit_audit_receipt(
                    status="error",
                    committed=False,
                    error=str(exc_val) or exc_type.__name__,
                    error_type=exc_type.__name__,
                )
                return False

            self.delta = self.environment.compute_delta()
            self.post_state_hash = self.environment.get_state_hash()
            self.verdict = await StateDeltaInspector.evaluate_async(
                self.delta,
                self.policy,
                command_or_input=self._effective_command_input(),
            )

            self.receipt = DryRunReceipt(
                tool_name=self.tool_name,
                pre_state_hash=self.pre_state_hash,
                post_state_hash=self.post_state_hash,
                state_delta=self.delta,
                verdict=self.verdict,
                committed=False,
            )

            if not self.verdict.is_safe:
                self.environment.rollback()
                self._is_active = False
                self._emit_audit_receipt(
                    status="error",
                    committed=False,
                    error=self.verdict.explanation,
                    error_type="InvariantViolationError",
                )
                raise InvariantViolationError(
                    f"Speculative execution aborted: {self.verdict.explanation}",
                    verdict=self.verdict,
                    delta=self.delta,
                )

            if self.auto_commit and not self.dry_run_only:
                self.environment.commit()
                self.receipt.committed = True
            else:
                self.environment.rollback()

            self._is_active = False
            self._emit_audit_receipt(
                status="success",
                committed=self.receipt.committed,
            )
            return True
        finally:
            if self._is_active:
                self.environment.rollback()
                self._is_active = False
