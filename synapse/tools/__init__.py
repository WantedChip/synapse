"""
MCP tools package for Synapse.

Exposes read-oriented and write-oriented tool definitions and registration helpers.
"""

from synapse.tools.definitions import (
    GetGraphContextParams,
    GetNoteParams,
    GraphContextResult,
    NoteContentResult,
    NoteNotFoundError,
    PathTraversalError,
    SearchResultItem,
    SearchVaultParams,
    ToolExecutionError,
    execute_get_graph_context,
    execute_get_note,
    execute_search_vault,
    get_current_context,
    get_graph_context,
    get_note,
    register_read_tools,
    search_vault,
    set_current_context,
)

__all__ = [
    "GetGraphContextParams",
    "GetNoteParams",
    "GraphContextResult",
    "NoteContentResult",
    "NoteNotFoundError",
    "PathTraversalError",
    "SearchResultItem",
    "SearchVaultParams",
    "ToolExecutionError",
    "execute_get_graph_context",
    "execute_get_note",
    "execute_search_vault",
    "get_current_context",
    "get_graph_context",
    "get_note",
    "register_read_tools",
    "search_vault",
    "set_current_context",
]
