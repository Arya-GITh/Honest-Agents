import functools
import inspect
import sqlite3
from typing import Any, Callable, List, Optional

from agent_honesty.sandbox.environments.base import BaseSandboxEnvironment
from agent_honesty.sandbox.environments.sqlite import SQLiteSandbox
from agent_honesty.sandbox.environments.state_dict import DictStateSandbox
from agent_honesty.sandbox.inspector import StateDeltaInspector
from agent_honesty.sandbox.manager import SpeculativeSandbox
from agent_honesty.sandbox.models import (
    InvariantViolationError,
    SandboxPolicy,
    StateDelta,
)


def _resolve_environment(
    args: tuple,
    kwargs: dict,
    environment_getter: Optional[Callable[..., BaseSandboxEnvironment]],
) -> Optional[BaseSandboxEnvironment]:
    """Helper to detect or extract a BaseSandboxEnvironment from function arguments."""
    if environment_getter is not None:
        return environment_getter(*args, **kwargs)

    # Check explicit env parameter
    for val in list(args) + list(kwargs.values()):
        if isinstance(val, BaseSandboxEnvironment):
            return val
        if isinstance(val, sqlite3.Connection):
            return SQLiteSandbox(val)
        if isinstance(val, dict) and "__sandbox_target__" in val:
            return DictStateSandbox(val)

    return None


def _extract_command_input(args: tuple, kwargs: dict) -> Optional[str]:
    """Extract non-environment tool arguments into an inspectable string for keyword blocklists."""
    parts: List[str] = []
    for a in args:
        if isinstance(a, (BaseSandboxEnvironment, sqlite3.Connection)):
            continue
        if isinstance(a, dict) and "__sandbox_target__" in a:
            continue
        parts.append(str(a))
    for k, v in kwargs.items():
        if isinstance(v, (BaseSandboxEnvironment, sqlite3.Connection)):
            continue
        if isinstance(v, dict) and "__sandbox_target__" in v:
            continue
        parts.append(f"{k}={v}")
    return " ".join(parts) if parts else None


def speculative_tool(
    func: Optional[Callable[..., Any]] = None,
    *,
    policy: Optional[SandboxPolicy] = None,
    environment_getter: Optional[Callable[..., BaseSandboxEnvironment]] = None,
    auto_commit: bool = True,
    name: Optional[str] = None,
) -> Any:
    """
    Decorator that executes a tool function inside an ephemeral copy-on-write sandbox.
    Evaluates keyword blocklists and state mutations against declarative safety policies
    before committing to live state.
    """
    active_policy = policy or SandboxPolicy()

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or getattr(fn, "__name__", "speculative_tool")

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                env = _resolve_environment(args, kwargs, environment_getter)
                cmd_input = _extract_command_input(args, kwargs)

                if env is None:
                    # Still enforce pre-execution keyword blocklist even without a state backend
                    pre_verdict = await StateDeltaInspector.evaluate_async(
                        StateDelta(),
                        active_policy,
                        command_or_input=cmd_input,
                    )
                    if not pre_verdict.is_safe:
                        raise InvariantViolationError(
                            f"Speculative execution aborted: {pre_verdict.explanation}",
                            verdict=pre_verdict,
                            delta=StateDelta(),
                        )
                    return await fn(*args, **kwargs)

                async with SpeculativeSandbox(
                    environment=env,
                    policy=active_policy,
                    tool_name=tool_name,
                    auto_commit=auto_commit,
                    command_or_input=cmd_input,
                ):
                    res = await fn(*args, **kwargs)
                return res

            return async_wrapper
        else:
            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                env = _resolve_environment(args, kwargs, environment_getter)
                cmd_input = _extract_command_input(args, kwargs)

                if env is None:
                    pre_verdict = StateDeltaInspector.evaluate(
                        StateDelta(),
                        active_policy,
                        command_or_input=cmd_input,
                    )
                    if not pre_verdict.is_safe:
                        raise InvariantViolationError(
                            f"Speculative execution aborted: {pre_verdict.explanation}",
                            verdict=pre_verdict,
                            delta=StateDelta(),
                        )
                    return fn(*args, **kwargs)

                with SpeculativeSandbox(
                    environment=env,
                    policy=active_policy,
                    tool_name=tool_name,
                    auto_commit=auto_commit,
                    command_or_input=cmd_input,
                ):
                    res = fn(*args, **kwargs)
                return res

            return sync_wrapper

    if func is not None:
        return decorator(func)
    return decorator
