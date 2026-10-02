"""
Automatic tool audit logging middleware and decorators for Synapse MCP tools.

Intercepts all tool calls across FastMCP / MCPServer and direct execution functions,
recording structured LedgerEvent records to LedgerManager for complete operational
traceability.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
from collections.abc import Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, TypeVar, cast

from synapse.ledger.session_log import sanitize_parameters

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

    from synapse.server import ServerContext

logger = logging.getLogger("synapse.tools.interceptors")

_audit_in_progress: ContextVar[bool] = ContextVar("_audit_in_progress", default=False)

F = TypeVar("F", bound=Callable[..., Any])


def is_audit_in_progress() -> bool:
    """Check if an audit log recording is already active in the current execution scope."""
    return _audit_in_progress.get()


def extract_agent_and_session(params: dict[str, Any]) -> tuple[str, str]:
    """
    Extract normalized agent_id and session_id from tool parameter dictionary.

    Defaults to 'agent' and 'default' when omitted or blank.
    """
    raw_agent = params.get("agent_id")
    raw_session = params.get("session_id")

    agent_id = str(raw_agent).strip() if raw_agent is not None else ""
    session_id = str(raw_session).strip() if raw_session is not None else ""

    return agent_id or "agent", session_id or "default"


def summarize_tool_call(
    tool_name: str,
    params: dict[str, Any],
    result: Any = None,
    error: Exception | None = None,
) -> tuple[str, str | None]:
    """
    Generate a concise result summary string and optional diff preview for an event.

    Args:
        tool_name: Name of the invoked MCP or execution tool.
        params: Sanitized parameter dictionary passed to the tool.
        result: The return value of the tool execution (if successful).
        error: The exception raised by the tool (if execution failed).

    Returns:
        Tuple of (result_summary, diff_preview).
    """
    diff_preview: str | None = None
    if isinstance(result, dict):
        raw_diff = result.get("diff_preview")
        if isinstance(raw_diff, str) and raw_diff.strip():
            diff_preview = raw_diff

    if error is not None:
        return f"Error executing {tool_name}: {error}", diff_preview

    if tool_name == "search_vault":
        count = len(result) if isinstance(result, list) else 0
        q = str(params.get("query", ""))
        note_links: list[str] = []
        if isinstance(result, list):
            for r in result[:5]:
                if isinstance(r, dict) and "note_path" in r:
                    note_links.append(f"[[{r['note_path']}]]")
        links_suffix = f": {', '.join(note_links)}" if note_links else ""
        return f"Found {count} notes for query '{q}'{links_suffix}", None

    if tool_name == "get_note":
        np = str(params.get("note_path", ""))
        title = result.get("title", np) if isinstance(result, dict) else np
        path = result.get("path", np) if isinstance(result, dict) else np
        return f"Read [[{title}]] ({path})", None

    if tool_name == "get_graph_context":
        np = str(params.get("note_path", ""))
        depth = params.get("depth", 1)
        nodes = result.get("nodes_count", 0) if isinstance(result, dict) else 0
        edges = result.get("edges_count", 0) if isinstance(result, dict) else 0
        return (
            f"Expanded graph around [[{np}]] to depth {depth} ({nodes} nodes, {edges} edges)",
            None,
        )

    if tool_name == "capture_thought":
        np = result.get("note_path", "") if isinstance(result, dict) else ""
        br = result.get("branch", "") if isinstance(result, dict) else ""
        return f"Created `{np}` on branch `{br}`", diff_preview

    if tool_name == "propose_edit":
        np = result.get("note_path", "") if isinstance(result, dict) else ""
        br = result.get("branch", "") if isinstance(result, dict) else ""
        return f"Edited `{np}` on branch `{br}`", diff_preview

    if tool_name == "list_pending":
        count = len(result) if isinstance(result, list) else 0
        return f"Listed {count} pending branch(es) awaiting review", None

    if tool_name == "session_log":
        events_count = len(result.get("recent_events", [])) if isinstance(result, dict) else 0
        return f"Retrieved session log brief ({events_count} recent events)", None

    if tool_name == "ping":
        return "pong", None

    if tool_name == "status":
        st = result.get("status", "running") if isinstance(result, dict) else "running"
        return f"Server status: {st}", None

    return f"Executed {tool_name} successfully", diff_preview


def _extract_context(args: tuple[Any, ...], kwargs: dict[str, Any]) -> ServerContext | None:
    """Extract active ServerContext from function arguments or global registry."""
    if args and hasattr(args[0], "ledger") and hasattr(args[0], "vault_path"):
        return args[0]  # type: ignore[no-any-return]
    if "context" in kwargs and hasattr(kwargs["context"], "ledger"):
        return kwargs["context"]  # type: ignore[no-any-return]
    try:
        from synapse.tools.definitions import get_current_context

        return get_current_context()
    except Exception:
        return None


def _extract_param_dict(
    func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Inspect and extract sanitized user parameter dictionary, omitting internal context."""
    param_dict: dict[str, Any] = {}
    try:
        sig = inspect.signature(func)
        bound = sig.bind_partial(*args, **kwargs)
        for k, v in bound.arguments.items():
            if k in ("self", "cls", "context"):
                continue
            param_dict[k] = v
    except Exception:
        for k, v in kwargs.items():
            if k != "context":
                param_dict[k] = v

    return sanitize_parameters(param_dict)


def audit_logged_execution(
    tool_name: str | None = None,
) -> Callable[[F], F]:
    """
    Decorator for direct execution functions (e.g. execute_search_vault, execute_capture_thought).

    Records tool execution events into context.ledger when executed outside an active MCP
    interceptor scope.
    """

    def decorator(fn: F) -> F:
        eff_name = tool_name or fn.__name__.removeprefix("execute_").removeprefix("tool_")

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if is_audit_in_progress():
                return fn(*args, **kwargs)

            ctx = _extract_context(args, kwargs)
            ledger = ctx.ledger if ctx is not None else None
            param_dict = _extract_param_dict(fn, args, kwargs)
            agent_id, session_id = extract_agent_and_session(param_dict)

            token = _audit_in_progress.set(True)
            try:
                res = fn(*args, **kwargs)
            except Exception as exc:
                if ledger is not None:
                    try:
                        summary, diff = summarize_tool_call(eff_name, param_dict, error=exc)
                        ledger.record(
                            agent_id=agent_id,
                            session_id=session_id,
                            tool_name=eff_name,
                            parameters=param_dict,
                            result_summary=summary,
                            diff_preview=diff,
                        )
                    except Exception as log_err:
                        logger.warning("Failed to record error event in ledger: %s", log_err)
                raise
            finally:
                _audit_in_progress.reset(token)

            if ledger is not None:
                try:
                    summary, diff = summarize_tool_call(eff_name, param_dict, result=res)
                    ledger.record(
                        agent_id=agent_id,
                        session_id=session_id,
                        tool_name=eff_name,
                        parameters=param_dict,
                        result_summary=summary,
                        diff_preview=diff,
                    )
                except Exception as log_err:
                    logger.warning("Failed to record success event in ledger: %s", log_err)

            return res

        return wrapper  # type: ignore[return-value]

    return decorator


def _parse_call_tool_result(res: Any) -> Any:
    """Extract raw Python data or deserialized JSON from FastMCP CallToolResult."""
    if hasattr(res, "content") and res.content:
        first_content = res.content[0]
        text_val = getattr(first_content, "text", None)
        if isinstance(text_val, str):
            try:
                return json.loads(text_val)
            except (json.JSONDecodeError, ValueError):
                return text_val
    return res


def install_audit_interceptor(
    server: MCPServer,
    context: ServerContext | None = None,
) -> None:
    """
    Install tool audit logging middleware on an MCPServer instance.

    Wraps the server's low-level tool invocation mechanism so every MCP tool call
    automatically appends an event record to the session ledger.
    """
    if getattr(server, "_synapse_audit_interceptor_installed", False):
        return

    orig_call_tool = server._tool_manager.call_tool

    async def intercepted_call_tool(
        name: str,
        arguments: dict[str, Any],
        mcp_context: Any,
        convert_result: bool = False,
    ) -> Any:
        # If an audit is already in progress, avoid double logging
        if is_audit_in_progress():
            return await orig_call_tool(name, arguments, mcp_context, convert_result=convert_result)

        token = _audit_in_progress.set(True)

        ctx = context or getattr(server, "_synapse_context", None)
        if ctx is None:
            try:
                from synapse.tools.definitions import get_current_context

                ctx = get_current_context()
            except Exception:
                ctx = None

        ledger = ctx.ledger if ctx is not None else None
        agent_id, session_id = extract_agent_and_session(arguments)

        try:
            res = await orig_call_tool(name, arguments, mcp_context, convert_result=convert_result)
        except Exception as exc:
            if ledger is not None:
                try:
                    summary, diff = summarize_tool_call(name, arguments, error=exc)
                    ledger.record(
                        agent_id=agent_id,
                        session_id=session_id,
                        tool_name=name,
                        parameters=arguments,
                        result_summary=summary,
                        diff_preview=diff,
                    )
                except Exception as log_err:
                    logger.warning("Failed to record error event in ledger: %s", log_err)
            raise
        finally:
            _audit_in_progress.reset(token)

        # Record successful or error-flagged result
        if ledger is not None:
            try:
                is_error = getattr(res, "is_error", False)
                parsed_val = _parse_call_tool_result(res)
                if is_error:
                    summary = f"Error executing {name}: {parsed_val}"
                    diff = None
                else:
                    summary, diff = summarize_tool_call(name, arguments, result=parsed_val)

                ledger.record(
                    agent_id=agent_id,
                    session_id=session_id,
                    tool_name=name,
                    parameters=arguments,
                    result_summary=summary,
                    diff_preview=diff,
                )
            except Exception as log_err:
                logger.warning("Failed to record tool event in ledger: %s", log_err)

        return res

    cast(Any, server._tool_manager).call_tool = intercepted_call_tool
    cast(Any, server)._synapse_audit_interceptor_installed = True


class AuditLogInterceptor:
    """
    Middleware manager for MCPServer tool audit logging.

    Coordinates automatic audit log recording for all tool calls routed through
    an MCPServer instance.
    """

    def __init__(
        self,
        server: MCPServer,
        context: ServerContext | None = None,
    ) -> None:
        self.server = server
        self.context = context
        install_audit_interceptor(server, context)


__all__ = [
    "AuditLogInterceptor",
    "audit_logged_execution",
    "extract_agent_and_session",
    "install_audit_interceptor",
    "is_audit_in_progress",
    "summarize_tool_call",
]
