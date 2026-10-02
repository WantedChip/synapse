"""Synapse: A Git-Mediated, Multi-Agent Memory Sidecar for Obsidian."""

from synapse.config import SynapseConfig, load_config
from synapse.models import (
    GraphEdge,
    GraphNode,
    IndexState,
    MarkdownChunk,
    NoteMetadata,
    Subgraph,
)
from synapse.server import ServerContext, server
from synapse.tools import get_graph_context, get_note, register_read_tools, search_vault
from synapse.write import (
    AgentNoteFrontmatter,
    AmbiguousMatchError,
    GitManager,
    GitWorktreeManager,
    PatchApplicationError,
    PatchError,
    PatchFormatError,
    TargetNotFoundError,
    VaultNotGitRepositoryError,
    WorktreeError,
    apply_patch,
    apply_search_replace,
    apply_unified_diff,
    format_agent_note,
    generate_note_id,
    generate_unified_diff,
    merge_existing_frontmatter,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SynapseConfig",
    "load_config",
    "NoteMetadata",
    "MarkdownChunk",
    "GraphNode",
    "GraphEdge",
    "IndexState",
    "Subgraph",
    "ServerContext",
    "server",
    "get_graph_context",
    "get_note",
    "register_read_tools",
    "search_vault",
    "GitManager",
    "GitWorktreeManager",
    "VaultNotGitRepositoryError",
    "WorktreeError",
    "AgentNoteFrontmatter",
    "generate_note_id",
    "format_agent_note",
    "merge_existing_frontmatter",
    "PatchError",
    "PatchFormatError",
    "PatchApplicationError",
    "AmbiguousMatchError",
    "TargetNotFoundError",
    "apply_patch",
    "apply_unified_diff",
    "apply_search_replace",
    "generate_unified_diff",
]
