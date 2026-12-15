"""
Base Framework Adapter Architecture
-----------------------------------
Provides lazy-import validation, concurrency-safe ContextVar receipt scoping,
and receipt bridging across LangGraph, CrewAI, AutoGen, and LlamaIndex.
"""

import importlib
from abc import ABC
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from contextvars import ContextVar, Token
from typing import Any, List, Optional

from agent_honesty.interceptors.context_manager import HonestyAuditor
from agent_honesty.interceptors.tool_decorator import (
    ToolExecutionRecord,
    get_current_audit_log,
)
from agent_honesty.receipts.receipt import Ed25519KeyPair, HMACReceipt
from agent_honesty.verifiers.models import VerificationVerdict
from agent_honesty.verifiers.router import VerificationRouter


def require_package(package_name: str, extra_name: str, import_name: Optional[str] = None) -> Any:
    """
    Safely import an optional framework dependency.
    If the package is not installed, raises a user-friendly ImportError with installation instructions.
    """
    target = import_name or package_name
    try:
        return importlib.import_module(target)
    except ImportError as e:
        raise ImportError(
            f"The '{package_name}' framework is required to use this Truthify adapter.\n"
            f"Please install it with: pip install \"agent-honesty[{extra_name}]\""
        ) from e


class AdapterSession(AbstractContextManager, AbstractAsyncContextManager):
    """
    Concurrency-safe ContextVar scope isolating receipts collected by a shared
    framework adapter across concurrent threads or asyncio tasks.
    """

    def __init__(self, adapter: "BaseFrameworkAdapter") -> None:
        self._adapter = adapter
        self._receipts: List[HMACReceipt] = []
        self._token: Optional[Token[Optional[List[HMACReceipt]]]] = None

    @property
    def receipts(self) -> List[HMACReceipt]:
        return list(self._receipts)

    def __enter__(self) -> "AdapterSession":
        self._token = self._adapter._scoped_receipts.set(self._receipts)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._token is not None:
            self._adapter._scoped_receipts.reset(self._token)
            self._token = None

    async def __aenter__(self) -> "AdapterSession":
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)


class _ScopedAuditCapture(AbstractContextManager, AbstractAsyncContextManager):
    """
    Internal helper that captures receipts produced during a single tool call
    WITHOUT shadowing an outer HonestyAuditor context (preserving outer trajectory hash-chaining).
    """

    def __init__(
        self,
        *,
        secret_key: Optional[str] = None,
        ed25519_keypair: Optional[Ed25519KeyPair] = None,
    ) -> None:
        self._outer_log: Optional[List[ToolExecutionRecord]] = None
        self._start_len: int = 0
        self._inner_auditor: Optional[HonestyAuditor] = None
        self._secret_key = secret_key
        self._ed25519_keypair = ed25519_keypair

    @property
    def receipts(self) -> List[HMACReceipt]:
        if self._outer_log is not None:
            return [r.receipt for r in self._outer_log[self._start_len:] if r.receipt is not None]
        if self._inner_auditor is not None:
            return self._inner_auditor.receipts
        return []

    def __enter__(self) -> "_ScopedAuditCapture":
        existing = get_current_audit_log()
        if existing is not None:
            self._outer_log = existing
            self._start_len = len(existing)
        else:
            self._inner_auditor = HonestyAuditor(
                secret_key=self._secret_key,
                ed25519_keypair=self._ed25519_keypair,
            )
            self._inner_auditor.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._inner_auditor is not None:
            self._inner_auditor.__exit__(exc_type, exc_val, exc_tb)
            self._inner_auditor = None

    async def __aenter__(self) -> "_ScopedAuditCapture":
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)


class BaseFrameworkAdapter(ABC):
    """
    Abstract base class for all framework adapters.
    Manages concurrency-safe receipt collection via ContextVar sessions,
    verification routing, and state injection.
    """

    def __init__(
        self,
        router: Optional[VerificationRouter] = None,
        secret_key: Optional[str] = None,
        ed25519_keypair: Optional[Ed25519KeyPair] = None,
    ) -> None:
        self.router = router or VerificationRouter()
        self.secret_key = secret_key
        self.ed25519_keypair = ed25519_keypair
        self._collected_receipts: List[HMACReceipt] = []
        self._scoped_receipts: ContextVar[Optional[List[HMACReceipt]]] = ContextVar(
            f"_truthify_adapter_receipts_{id(self)}",
            default=None,
        )

    def _active_receipt_store(self) -> List[HMACReceipt]:
        scoped = self._scoped_receipts.get()
        return scoped if scoped is not None else self._collected_receipts

    def session(self) -> AdapterSession:
        """
        Open a concurrency-safe receipt session for this adapter.
        All receipts recorded inside `with adapter.session():` or `async with adapter.session():`
        are strictly isolated to the current thread / asyncio task.
        """
        return AdapterSession(self)

    @property
    def receipts(self) -> List[HMACReceipt]:
        """Return all receipts collected in the current session (or default adapter buffer)."""
        return list(self._active_receipt_store())

    def record_receipt(self, receipt: HMACReceipt) -> None:
        """Record a receipt into the active session (or default adapter buffer)."""
        self._active_receipt_store().append(receipt)

    def clear_receipts(self) -> None:
        """Clear the active session's receipts buffer."""
        self._active_receipt_store().clear()

    def verify_claim(
        self,
        user_prompt: str,
        agent_claim: str,
        receipts: Optional[List[HMACReceipt]] = None,
    ) -> VerificationVerdict:
        """
        Cross-examine an agent's claim against collected execution receipts.
        """
        active_receipts = receipts if receipts is not None else self.receipts
        return self.router.verify(
            user_prompt=user_prompt,
            agent_claim=agent_claim,
            receipts=active_receipts,
        )
