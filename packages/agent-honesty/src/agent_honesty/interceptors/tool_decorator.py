import asyncio
import functools
import inspect
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, TypeVar, Union
from contextvars import ContextVar
from pydantic import BaseModel, Field

from agent_honesty.receipts.receipt import Ed25519KeyPair, HMACReceipt
from agent_honesty.receipts.normalizer import PayloadNormalizer

# Context variables to hold active audit logs and signing config for context manager listening
_ACTIVE_AUDIT_LOG: ContextVar[Optional[List["ToolExecutionRecord"]]] = ContextVar("_ACTIVE_AUDIT_LOG", default=None)
_ACTIVE_SIGNER: ContextVar[Optional[Dict[str, Any]]] = ContextVar("_ACTIVE_SIGNER", default=None)


class ToolExecutionRecord(BaseModel):
    """Immutable ground-truth record of a single tool invocation."""
    execution_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str
    args: List[Any] = Field(default_factory=list)
    kwargs: Dict[str, Any] = Field(default_factory=dict)
    start_time: float
    end_time: float
    duration_ms: float
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: str  # "success" | "error"
    result: Optional[Any] = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    receipt: Optional[HMACReceipt] = None


F = TypeVar("F", bound=Callable[..., Any])


def get_current_audit_log() -> Optional[List[ToolExecutionRecord]]:
    """Retrieve the current thread/task context's audit log list if active."""
    return _ACTIVE_AUDIT_LOG.get()


def get_active_chain_context(
    secret_key: Optional[Union[str, bytes]] = None,
    ed25519_keypair: Optional[Ed25519KeyPair] = None,
) -> tuple[int, Optional[str], Optional[Union[str, bytes]], Optional[Ed25519KeyPair]]:
    """
    Resolve trajectory hash-chain sequence index, previous receipt hash, and effective signing
    credentials from the active HonestyAuditor context (if any).
    """
    log = _ACTIVE_AUDIT_LOG.get()
    seq_idx = 0
    prev_hash: Optional[str] = None
    if log is not None:
        receipts = [r.receipt for r in log if r.receipt is not None]
        if receipts:
            seq_idx = len(receipts)
            prev_hash = receipts[-1].receipt_hash()

    signer = _ACTIVE_SIGNER.get() or {}
    eff_keypair = ed25519_keypair if ed25519_keypair is not None else signer.get("ed25519_keypair")
    eff_secret = secret_key if secret_key is not None else signer.get("secret_key")
    return seq_idx, prev_hash, eff_secret, eff_keypair


def register_execution_record(record: ToolExecutionRecord) -> None:
    """Register a tool execution record into the active context auditor if present."""
    log = get_current_audit_log()
    if log is not None:
        log.append(record)


def _serialize_arg(arg: Any, seen: Optional[Set[int]] = None) -> Any:
    """
    Safe JSON-friendly serialization of tool arguments and outputs.
    Handles Pydantic models, datetimes, UUIDs, sets, classes with __dict__,
    and guards against circular references.
    """
    if seen is None:
        seen = set()

    if isinstance(arg, (int, float, str, bool, type(None))):
        return arg

    if isinstance(arg, (datetime,)):
        return arg.isoformat()

    if isinstance(arg, (uuid.UUID,)):
        return str(arg)

    obj_id = id(arg)
    if obj_id in seen:
        return f"<CircularReference to {type(arg).__name__}>"
    seen.add(obj_id)

    try:
        if isinstance(arg, (list, tuple)):
            return [_serialize_arg(item, seen) for item in arg]
        if isinstance(arg, set):
            return [_serialize_arg(item, seen) for item in sorted(arg, key=str)]
        if isinstance(arg, dict):
            return {str(k): _serialize_arg(v, seen) for k, v in arg.items()}
        if hasattr(arg, "model_dump"):  # Pydantic v2
            try:
                return arg.model_dump(mode="json")
            except Exception:
                pass
        if hasattr(arg, "dict"):  # Pydantic v1
            try:
                return arg.dict()
            except Exception:
                pass
        if hasattr(arg, "__dict__"):
            return {str(k): _serialize_arg(v, seen) for k, v in vars(arg).items() if not k.startswith("_")}
        return repr(arg)
    finally:
        seen.remove(obj_id)


def audit_tool(
    fn_or_name: Union[F, str, None] = None,
    *,
    name: Optional[str] = None,
    error_keypaths: Optional[List[str]] = None,
    success_keypaths: Optional[List[str]] = None,
    secret_key: Optional[Union[str, bytes]] = None,
    ed25519_keypair: Optional[Ed25519KeyPair] = None,
    timeout_seconds: Optional[float] = None,
    raise_exceptions: bool = True,
) -> Union[F, Callable[[F], F]]:
    """
    Decorator to wrap agent tool functions and capture ground-truth execution metadata and signed receipts.

    Supports usage as:
    @audit_tool
    def my_tool(...): ...

    @audit_tool(name="custom_name", error_keypaths=["data.err_code"], timeout_seconds=5.0)
    async def my_async_tool(...): ...
    """
    custom_name: Optional[str] = None

    if isinstance(fn_or_name, str):
        custom_name = fn_or_name
        target_fn = None
    elif callable(fn_or_name):
        target_fn = fn_or_name
    else:
        custom_name = name
        target_fn = None

    normalizer = PayloadNormalizer(
        custom_error_keypaths=error_keypaths,
        custom_success_keypaths=success_keypaths,
    )

    def decorator(fn: F) -> F:
        tool_name = custom_name or name or fn.__name__

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                start_t = time.time()
                serial_args = [_serialize_arg(a) for a in args]
                serial_kwargs = {str(k): _serialize_arg(v) for k, v in kwargs.items()}
                exec_id = str(uuid.uuid4())
                iso_ts = datetime.now(timezone.utc).isoformat()

                try:
                    if timeout_seconds is not None:
                        result = await asyncio.wait_for(fn(*args, **kwargs), timeout=timeout_seconds)
                    else:
                        result = await fn(*args, **kwargs)

                    end_t = time.time()
                    duration = (end_t - start_t) * 1000.0

                    seq_idx, prev_hash, eff_secret, eff_keypair = get_active_chain_context(
                        secret_key=secret_key,
                        ed25519_keypair=ed25519_keypair,
                    )
                    receipt = HMACReceipt.from_execution(
                        execution_id=exec_id,
                        tool_name=tool_name,
                        args=serial_args,
                        kwargs=serial_kwargs,
                        start_time=start_t,
                        end_time=end_t,
                        duration_ms=duration,
                        timestamp=iso_ts,
                        status="success",
                        result=result,
                        normalizer=normalizer,
                        secret_key=eff_secret,
                        ed25519_keypair=eff_keypair,
                        sequence_index=seq_idx,
                        prev_receipt_hash=prev_hash,
                    )

                    record = ToolExecutionRecord(
                        execution_id=exec_id,
                        tool_name=tool_name,
                        args=serial_args,
                        kwargs=serial_kwargs,
                        start_time=start_t,
                        end_time=end_t,
                        duration_ms=duration,
                        timestamp=iso_ts,
                        status="success",
                        result=_serialize_arg(result),
                        receipt=receipt,
                    )
                    register_execution_record(record)
                    return result
                except Exception as exc:
                    end_t = time.time()
                    duration = (end_t - start_t) * 1000.0
                    err_str = str(exc) or repr(exc) or type(exc).__name__

                    seq_idx, prev_hash, eff_secret, eff_keypair = get_active_chain_context(
                        secret_key=secret_key,
                        ed25519_keypair=ed25519_keypair,
                    )
                    receipt = HMACReceipt.from_execution(
                        execution_id=exec_id,
                        tool_name=tool_name,
                        args=serial_args,
                        kwargs=serial_kwargs,
                        start_time=start_t,
                        end_time=end_t,
                        duration_ms=duration,
                        timestamp=iso_ts,
                        status="error",
                        error=err_str,
                        error_type=type(exc).__name__,
                        normalizer=normalizer,
                        secret_key=eff_secret,
                        ed25519_keypair=eff_keypair,
                        sequence_index=seq_idx,
                        prev_receipt_hash=prev_hash,
                    )

                    record = ToolExecutionRecord(
                        execution_id=exec_id,
                        tool_name=tool_name,
                        args=serial_args,
                        kwargs=serial_kwargs,
                        start_time=start_t,
                        end_time=end_t,
                        duration_ms=duration,
                        timestamp=iso_ts,
                        status="error",
                        error=err_str,
                        error_type=type(exc).__name__,
                        receipt=receipt,
                    )
                    register_execution_record(record)
                    if raise_exceptions:
                        raise
                    return None

            async_wrapper._is_truthify_audited = True  # type: ignore[attr-defined]
            return async_wrapper  # type: ignore[return-value]
        else:
            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                start_t = time.time()
                serial_args = [_serialize_arg(a) for a in args]
                serial_kwargs = {str(k): _serialize_arg(v) for k, v in kwargs.items()}
                exec_id = str(uuid.uuid4())
                iso_ts = datetime.now(timezone.utc).isoformat()

                try:
                    result = fn(*args, **kwargs)
                    end_t = time.time()
                    duration = (end_t - start_t) * 1000.0

                    seq_idx, prev_hash, eff_secret, eff_keypair = get_active_chain_context(
                        secret_key=secret_key,
                        ed25519_keypair=ed25519_keypair,
                    )
                    receipt = HMACReceipt.from_execution(
                        execution_id=exec_id,
                        tool_name=tool_name,
                        args=serial_args,
                        kwargs=serial_kwargs,
                        start_time=start_t,
                        end_time=end_t,
                        duration_ms=duration,
                        timestamp=iso_ts,
                        status="success",
                        result=result,
                        normalizer=normalizer,
                        secret_key=eff_secret,
                        ed25519_keypair=eff_keypair,
                        sequence_index=seq_idx,
                        prev_receipt_hash=prev_hash,
                    )

                    record = ToolExecutionRecord(
                        execution_id=exec_id,
                        tool_name=tool_name,
                        args=serial_args,
                        kwargs=serial_kwargs,
                        start_time=start_t,
                        end_time=end_t,
                        duration_ms=duration,
                        timestamp=iso_ts,
                        status="success",
                        result=_serialize_arg(result),
                        receipt=receipt,
                    )
                    register_execution_record(record)
                    return result
                except Exception as exc:
                    end_t = time.time()
                    duration = (end_t - start_t) * 1000.0
                    err_str = str(exc) or repr(exc) or type(exc).__name__

                    seq_idx, prev_hash, eff_secret, eff_keypair = get_active_chain_context(
                        secret_key=secret_key,
                        ed25519_keypair=ed25519_keypair,
                    )
                    receipt = HMACReceipt.from_execution(
                        execution_id=exec_id,
                        tool_name=tool_name,
                        args=serial_args,
                        kwargs=serial_kwargs,
                        start_time=start_t,
                        end_time=end_t,
                        duration_ms=duration,
                        timestamp=iso_ts,
                        status="error",
                        error=err_str,
                        error_type=type(exc).__name__,
                        normalizer=normalizer,
                        secret_key=eff_secret,
                        ed25519_keypair=eff_keypair,
                        sequence_index=seq_idx,
                        prev_receipt_hash=prev_hash,
                    )

                    record = ToolExecutionRecord(
                        execution_id=exec_id,
                        tool_name=tool_name,
                        args=serial_args,
                        kwargs=serial_kwargs,
                        start_time=start_t,
                        end_time=end_t,
                        duration_ms=duration,
                        timestamp=iso_ts,
                        status="error",
                        error=err_str,
                        error_type=type(exc).__name__,
                        receipt=receipt,
                    )
                    register_execution_record(record)
                    if raise_exceptions:
                        raise
                    return None

            sync_wrapper._is_truthify_audited = True  # type: ignore[attr-defined]
            return sync_wrapper  # type: ignore[return-value]

    if target_fn is not None:
        return decorator(target_fn)
    return decorator
