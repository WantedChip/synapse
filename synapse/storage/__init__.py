"""Synapse storage layer: embedded LanceDB vector database and graph engine."""

from synapse.storage.vector import (
    ChunkRecord,
    LanceVectorStore,
    VectorSearchResult,
    VectorStore,
    get_chunks_schema,
)

__all__ = [
    "ChunkRecord",
    "LanceVectorStore",
    "VectorSearchResult",
    "VectorStore",
    "get_chunks_schema",
]
