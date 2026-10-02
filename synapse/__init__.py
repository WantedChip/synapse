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
    GitManager,
    GitWorktreeManager,
    VaultNotGitRepositoryError,
    WorktreeError,
    format_agent_note,
    generate_note_id,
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
]
