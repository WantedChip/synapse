"""LanceDB embedded vector table manager for zero-ops local vector similarity search."""

from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar, cast

import lancedb
import pyarrow as pa
from lancedb.query import LanceVectorQueryBuilder
from pydantic import BaseModel, Field

from synapse.models import MarkdownChunk

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def _synchronized(func: F) -> F:
    """Decorator ensuring method execution is serialized by the instance's reentrant lock."""

    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return func(self, *args, **kwargs)

    return cast(F, wrapper)


DEFAULT_TABLE_NAME = "chunks"
DEFAULT_VECTOR_DIM = 384


class ChunkRecord(BaseModel):
    """Pydantic schema representing a stored markdown chunk record in the vector database."""

    id: str
    note_path: str
    header_path: str | None = None
    content: str
    vector: list[float]
    tags: list[str] = Field(default_factory=list)
    status: str = "draft"
    mtime: float = 0.0


class VectorSearchResult(BaseModel):
    """Result of a vector similarity search including distance and cosine similarity score."""

    id: str
    note_path: str
    header_path: str | None = None
    content: str
    vector: list[float] | None = None
    tags: list[str] = Field(default_factory=list)
    status: str = "draft"
    mtime: float = 0.0
    distance: float
    score: float


def get_chunks_schema(dimension: int = DEFAULT_VECTOR_DIM) -> pa.Schema:
    """
    Construct the PyArrow schema for the chunks table.

    Fields:
        id: Unique chunk identifier (str)
        note_path: Relative or canonical path to the parent note (str)
        header_path: Hierarchy breadcrumbs or section title (str | None)
        content: Chunk text payload (str)
        vector: Fixed-size embedding vector (list[float])
        tags: List of tags attached to note or chunk (list[str])
        status: Note review/lifecycle status (str)
        mtime: Source file modification timestamp (float)
    """
    return pa.schema(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("note_path", pa.string(), nullable=False),
            pa.field("header_path", pa.string(), nullable=True),
            pa.field("content", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), dimension), nullable=False),
            pa.field("tags", pa.list_(pa.string()), nullable=False),
            pa.field("status", pa.string(), nullable=False),
            pa.field("mtime", pa.float64(), nullable=False),
        ]
    )


class LanceVectorStore:
    """
    Embedded LanceDB vector store manager.

    Provides on-disk vector similarity search, upsert operations with automatic
    obsolete chunk replacement, and clean deletion semantics.
    """

    def __init__(
        self,
        database_dir: str | Path | None = None,
        table_name: str = DEFAULT_TABLE_NAME,
        dimension: int = DEFAULT_VECTOR_DIM,
        db_path: str | Path | None = None,
    ) -> None:
        if db_path is not None:
            self.db_path = Path(db_path).expanduser().resolve()
        elif database_dir is not None:
            resolved_dir = Path(database_dir).expanduser().resolve()
            if resolved_dir.name == "lancedb" or resolved_dir.suffix == ".lance":
                self.db_path = resolved_dir
            else:
                self.db_path = resolved_dir / "lancedb"
        else:
            self.db_path = (Path.home() / ".synapse" / "lancedb").resolve()

        self.db_path.mkdir(parents=True, exist_ok=True)
        self.table_name = table_name
        self.dimension = dimension
        self.schema = get_chunks_schema(dimension=self.dimension)

        self._lock = threading.RLock()
        with self._lock:
            self.db = lancedb.connect(str(self.db_path))
            self.table = self.db.create_table(self.table_name, schema=self.schema, exist_ok=True)

    @_synchronized
    def count(self) -> int:
        """Return the total number of chunks currently stored in the table."""
        return len(self.table)

    @_synchronized
    def delete_by_note_path(self, note_path: str) -> None:
        """
        Delete all chunks associated with a specific note path.

        Used during reindexing to remove obsolete chunks before inserting
        newly generated chunks, or on note deletion (tombstone cleanup).
        """
        escaped_path = note_path.replace("'", "''")
        self.table.delete(f"note_path = '{escaped_path}'")

    @_synchronized
    def delete_by_id(self, chunk_id: str) -> None:
        """Delete a single chunk by its unique ID."""
        escaped_id = chunk_id.replace("'", "''")
        self.table.delete(f"id = '{escaped_id}'")

    @_synchronized
    def upsert_note_chunks(
        self,
        note_path: str,
        chunks: Sequence[ChunkRecord | MarkdownChunk | dict[str, Any]],
        mtime: float | None = None,
    ) -> int:
        """
        Replace all stored chunks for a note with the provided chunks.

        Atomically purges any existing chunks for `note_path` before inserting
        the updated records to prevent duplicate or orphan chunk accumulation.

        Args:
            note_path: Relative or absolute note path identifier.
            chunks: Sequence of ChunkRecord, MarkdownChunk, or valid dicts.
            mtime: Optional modification timestamp to associate with all chunks.

        Returns:
            Number of chunks successfully inserted.
        """
        # 1. Delete all existing chunks for this note path
        self.delete_by_note_path(note_path)

        if not chunks:
            return 0

        # 2. Normalize chunks into schema-compliant records
        records: list[dict[str, Any]] = []
        for chunk in chunks:
            if isinstance(chunk, MarkdownChunk):
                if chunk.embedding is None:
                    raise ValueError(
                        f"MarkdownChunk '{chunk.id}' does not have an embedding vector. "
                        "Call embedder.embed_chunks() before upserting."
                    )
                if len(chunk.embedding) != self.dimension:
                    raise ValueError(
                        f"Embedding dimension mismatch for chunk '{chunk.id}': "
                        f"expected {self.dimension}, got {len(chunk.embedding)}"
                    )

                chunk_tags = list(
                    chunk.metadata.get(
                        "frontmatter_tags",
                        chunk.metadata.get("tags", []),
                    )
                )
                chunk_status = str(chunk.metadata.get("status", "draft"))
                chunk_mtime = float(
                    mtime if mtime is not None else chunk.metadata.get("mtime", 0.0)
                )

                records.append(
                    {
                        "id": chunk.id,
                        "note_path": note_path,
                        "header_path": chunk.header,
                        "content": chunk.content,
                        "vector": [float(v) for v in chunk.embedding],
                        "tags": chunk_tags,
                        "status": chunk_status,
                        "mtime": chunk_mtime,
                    }
                )
            elif isinstance(chunk, ChunkRecord):
                if len(chunk.vector) != self.dimension:
                    raise ValueError(
                        f"Embedding dimension mismatch for chunk '{chunk.id}': "
                        f"expected {self.dimension}, got {len(chunk.vector)}"
                    )
                rec = chunk.model_dump()
                rec["note_path"] = note_path
                if mtime is not None:
                    rec["mtime"] = float(mtime)
                records.append(rec)
            elif isinstance(chunk, dict):
                vec = chunk.get("vector") or chunk.get("embedding")
                if vec is None:
                    raise ValueError(
                        f"Chunk dict missing 'vector' or 'embedding' field: {chunk.get('id')}"
                    )
                if len(vec) != self.dimension:
                    raise ValueError(
                        f"Embedding dimension mismatch for chunk '{chunk.get('id')}': "
                        f"expected {self.dimension}, got {len(vec)}"
                    )
                records.append(
                    {
                        "id": str(chunk["id"]),
                        "note_path": note_path,
                        "header_path": chunk.get("header_path") or chunk.get("header"),
                        "content": str(chunk["content"]),
                        "vector": [float(v) for v in vec],
                        "tags": list(chunk.get("tags", [])),
                        "status": str(chunk.get("status", "draft")),
                        "mtime": float(mtime if mtime is not None else chunk.get("mtime", 0.0)),
                    }
                )
            else:
                raise TypeError(f"Unsupported chunk type: {type(chunk).__name__}")

        # 3. Insert new records
        self.table.add(records)
        return len(records)

    @_synchronized
    def search(
        self,
        query_vector: list[float],
        limit: int = 10,
        filter: str | None = None,
        status: str | None = None,
        note_path: str | None = None,
    ) -> list[VectorSearchResult]:
        """
        Execute vector similarity search returning top-k nearest chunks.

        Uses cosine distance metric. Distance represents cosine distance (1 - cos_sim),
        and score represents cosine similarity bounded in [0.0, 1.0].

        Args:
            query_vector: Query embedding vector matching table dimension.
            limit: Maximum number of nearest neighbors to return.
            filter: Optional raw SQL WHERE clause filter expression.
            status: Optional note status filter (e.g. 'draft', 'reviewed').
            note_path: Optional note path filter.

        Returns:
            List of VectorSearchResult objects sorted by nearest distance.
        """
        if len(query_vector) != self.dimension:
            raise ValueError(
                f"Query vector dimension mismatch: expected {self.dimension}, "
                f"got {len(query_vector)}"
            )

        if self.count() == 0:
            return []

        query = (
            cast(LanceVectorQueryBuilder, self.table.search(query_vector))
            .metric("cosine")
            .limit(limit)
        )

        conditions: list[str] = []
        if filter:
            conditions.append(f"({filter})")
        if note_path:
            escaped_path = note_path.replace("'", "''")
            conditions.append(f"note_path = '{escaped_path}'")
        if status:
            escaped_status = status.replace("'", "''")
            conditions.append(f"status = '{escaped_status}'")

        if conditions:
            query = query.where(" AND ".join(conditions))

        raw_results = query.to_list()
        results: list[VectorSearchResult] = []
        for r in raw_results:
            dist = float(r.get("_distance", 0.0))
            sim_score = max(0.0, 1.0 - dist)
            results.append(
                VectorSearchResult(
                    id=str(r["id"]),
                    note_path=str(r["note_path"]),
                    header_path=r.get("header_path"),
                    content=str(r["content"]),
                    vector=list(r["vector"]) if "vector" in r and r["vector"] is not None else None,
                    tags=list(r.get("tags", [])),
                    status=str(r.get("status", "draft")),
                    mtime=float(r.get("mtime", 0.0)),
                    distance=dist,
                    score=sim_score,
                )
            )
        return results

    @_synchronized
    def get_by_id(self, chunk_id: str) -> ChunkRecord | None:
        """Retrieve a stored chunk record by its ID, or None if not found."""
        escaped_id = chunk_id.replace("'", "''")
        raw = self.table.search().where(f"id = '{escaped_id}'").limit(1).to_list()
        if not raw:
            return None
        r = raw[0]
        return ChunkRecord(
            id=str(r["id"]),
            note_path=str(r["note_path"]),
            header_path=r.get("header_path"),
            content=str(r["content"]),
            vector=list(r["vector"]),
            tags=list(r.get("tags", [])),
            status=str(r.get("status", "draft")),
            mtime=float(r.get("mtime", 0.0)),
        )

    @_synchronized
    def get_by_note_path(self, note_path: str) -> list[ChunkRecord]:
        """Retrieve all stored chunk records belonging to a note path."""
        escaped_path = note_path.replace("'", "''")
        raw = self.table.search().where(f"note_path = '{escaped_path}'").to_list()
        return [
            ChunkRecord(
                id=str(r["id"]),
                note_path=str(r["note_path"]),
                header_path=r.get("header_path"),
                content=str(r["content"]),
                vector=list(r["vector"]),
                tags=list(r.get("tags", [])),
                status=str(r.get("status", "draft")),
                mtime=float(r.get("mtime", 0.0)),
            )
            for r in raw
        ]

    @_synchronized
    def clear(self) -> None:
        """Drop and recreate the chunks table, wiping all stored vectors."""
        self.db.drop_table(self.table_name)
        self.table = self.db.create_table(self.table_name, schema=self.schema, exist_ok=True)


VectorStore = LanceVectorStore
