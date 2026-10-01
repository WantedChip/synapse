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
]
