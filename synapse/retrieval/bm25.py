"""BM25 lexical index and keyword search engine for note chunks."""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from synapse.models import MarkdownChunk
from synapse.storage.vector import ChunkRecord

logger = logging.getLogger(__name__)

# Regular expression for word-boundary tokenization:
# Captures alphanumeric tokens and words with internal underscores,
# requiring at least one alphanumeric character (ignoring isolated punctuation/underscores).
WORD_REGEX = re.compile(r"\b[a-zA-Z0-9_]*[a-zA-Z0-9][a-zA-Z0-9_]*\b")


def tokenize(text: str) -> list[str]:
    """
    Tokenize text for BM25 indexing and querying.

    Applies lowercasing, word boundary tokenization, and punctuation handling
    while deliberately retaining stopwords to preserve precise keyword phrases.

    Args:
        text: Input string to tokenize.

    Returns:
        List of lowercased string tokens.
    """
    if not text:
        return []
    return WORD_REGEX.findall(text.lower())


def extract_searchable_tokens(
    content: str,
    header_path: str | None = None,
    note_path: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[str]:
    """
    Extract and combine tokenized terms from content, headers, path, and metadata.

    Ensures that exact keywords in chunk body, section headers, note titles,
    and attached tags can all be matched during BM25 search.
    """
    tokens: list[str] = []
    if note_path:
        tokens.extend(tokenize(note_path))
    if header_path:
        tokens.extend(tokenize(header_path))
    if metadata:
        title = metadata.get("title")
        if title and isinstance(title, str):
            tokens.extend(tokenize(title))
        tags = metadata.get("tags") or metadata.get("frontmatter_tags")
        if isinstance(tags, (list, set, tuple)):
            for t in tags:
                tokens.extend(tokenize(str(t)))
    tokens.extend(tokenize(content))
    return tokens


class BM25ChunkRecord(BaseModel):
    """Stored record representing an indexed chunk in the BM25 index."""

    id: str
    note_path: str
    content: str
    header_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tokens: list[str] = Field(default_factory=list)


class BM25SearchResult(BaseModel):
    """Result of a BM25 lexical search."""

    id: str
    note_path: str
    score: float
    content: str
    header_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BM25Index:
    """
    Thread-safe in-memory BM25 lexical search index for note chunks.

    Supports incremental additions, updates, note-level purges, and fast
    lexical retrieval with Robertson/Lucene non-negative IDF scoring.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._lock = threading.RLock()
        self._chunks: dict[str, BM25ChunkRecord] = {}
        self._note_chunks: dict[str, set[str]] = defaultdict(set)
        self._chunk_ids_order: list[str] = []
        self._bm25_model: BM25Okapi | None = None
        self._dirty: bool = False

    def count(self) -> int:
        """Return the number of indexed chunks."""
        with self._lock:
            return len(self._chunks)

    def __len__(self) -> int:
        return self.count()

    def _normalize_chunk(
        self,
        chunk: MarkdownChunk | ChunkRecord | BM25ChunkRecord | dict[str, Any],
    ) -> BM25ChunkRecord:
        """Convert arbitrary chunk representations into a standardized BM25ChunkRecord."""
        if isinstance(chunk, BM25ChunkRecord):
            if not chunk.tokens:
                chunk.tokens = extract_searchable_tokens(
                    content=chunk.content,
                    header_path=chunk.header_path,
                    note_path=chunk.note_path,
                    metadata=chunk.metadata,
                )
            return chunk

        if isinstance(chunk, MarkdownChunk):
            meta = dict(chunk.metadata)
            tokens = extract_searchable_tokens(
                content=chunk.content,
                header_path=chunk.header,
                note_path=chunk.note_path,
                metadata=meta,
            )
            return BM25ChunkRecord(
                id=chunk.id,
                note_path=chunk.note_path,
                content=chunk.content,
                header_path=chunk.header,
                metadata=meta,
                tokens=tokens,
            )

        if isinstance(chunk, ChunkRecord):
            meta = {
                "tags": list(chunk.tags),
                "status": chunk.status,
                "mtime": chunk.mtime,
            }
            tokens = extract_searchable_tokens(
                content=chunk.content,
                header_path=chunk.header_path,
                note_path=chunk.note_path,
                metadata=meta,
            )
            return BM25ChunkRecord(
                id=chunk.id,
                note_path=chunk.note_path,
                content=chunk.content,
                header_path=chunk.header_path,
                metadata=meta,
                tokens=tokens,
            )

        if isinstance(chunk, dict):
            cid = str(chunk["id"])
            note_path = str(chunk.get("note_path", ""))
            content = str(chunk.get("content", ""))
            header = chunk.get("header_path") or chunk.get("header")
            meta = dict(chunk.get("metadata", {}))
            if "tags" in chunk and "tags" not in meta:
                meta["tags"] = list(chunk["tags"])
            if "status" in chunk and "status" not in meta:
                meta["status"] = chunk["status"]
            tokens = extract_searchable_tokens(
                content=content,
                header_path=header,
                note_path=note_path,
                metadata=meta,
            )
            return BM25ChunkRecord(
                id=cid,
                note_path=note_path,
                content=content,
                header_path=header,
                metadata=meta,
                tokens=tokens,
            )

        raise TypeError(f"Unsupported chunk type for BM25 indexing: {type(chunk).__name__}")

    def add_chunk(
        self,
        chunk: MarkdownChunk | ChunkRecord | BM25ChunkRecord | dict[str, Any],
    ) -> None:
        """Add or update a single chunk in the index."""
        self.add_chunks([chunk])

    def add_chunks(
        self,
        chunks: Sequence[MarkdownChunk | ChunkRecord | BM25ChunkRecord | dict[str, Any]],
    ) -> int:
        """
        Add or update multiple chunks in the index.

        Existing chunk IDs are updated in-place without duplicating records.
        """
        if not chunks:
            return 0

        normalized = [self._normalize_chunk(c) for c in chunks]

        with self._lock:
            for rec in normalized:
                # If chunk previously belonged to another note path, remove old mapping
                if rec.id in self._chunks:
                    old_path = self._chunks[rec.id].note_path
                    if old_path != rec.note_path:
                        self._note_chunks[old_path].discard(rec.id)

                self._chunks[rec.id] = rec
                self._note_chunks[rec.note_path].add(rec.id)

            self._dirty = True
            return len(normalized)

    def remove_chunk(self, chunk_id: str) -> bool:
        """
        Remove a single chunk by ID.

        Returns True if the chunk was found and removed, False otherwise.
        """
        with self._lock:
            if chunk_id not in self._chunks:
                return False

            rec = self._chunks.pop(chunk_id)
            self._note_chunks[rec.note_path].discard(chunk_id)
            if not self._note_chunks[rec.note_path]:
                self._note_chunks.pop(rec.note_path, None)

            self._dirty = True
            return True

    def remove_note_chunks(self, note_path: str) -> int:
        """
        Remove all chunks associated with a specific note path.

        Used on note deletion or reindexing. Returns the count of removed chunks.
        """
        with self._lock:
            chunk_ids = list(self._note_chunks.get(note_path, set()))
            if not chunk_ids:
                return 0

            for cid in chunk_ids:
                self._chunks.pop(cid, None)

            self._note_chunks.pop(note_path, None)
            self._dirty = True
            return len(chunk_ids)

    def clear(self) -> None:
        """Wipe all chunks from the index."""
        with self._lock:
            self._chunks.clear()
            self._note_chunks.clear()
            self._chunk_ids_order.clear()
            self._bm25_model = None
            self._dirty = False

    def get_by_id(self, chunk_id: str) -> BM25ChunkRecord | None:
        """Retrieve a stored chunk record by its ID, or None if not found."""
        with self._lock:
            return self._chunks.get(chunk_id)

    def get_by_note_path(self, note_path: str) -> list[BM25ChunkRecord]:
        """Retrieve all stored chunk records belonging to a note path."""
        with self._lock:
            cids = self._note_chunks.get(note_path, set())
            return [self._chunks[cid] for cid in cids if cid in self._chunks]

    def _rebuild_model(self) -> None:
        """Reconstruct the underlying rank_bm25 model from current chunks."""
        self._chunk_ids_order = list(self._chunks.keys())
        if not self._chunk_ids_order:
            self._bm25_model = None
            self._dirty = False
            return

        has_tokens = any(bool(self._chunks[cid].tokens) for cid in self._chunk_ids_order)
        if not has_tokens:
            self._bm25_model = None
            self._dirty = False
            return

        corpus = [self._chunks[cid].tokens for cid in self._chunk_ids_order]
        model = BM25Okapi(corpus, k1=self.k1, b=self.b)

        # Apply Robertson / Lucene non-negative IDF:
        # IDF = log(1.0 + (N - freq + 0.5) / (freq + 0.5))
        nd: dict[str, int] = defaultdict(int)
        for doc in model.doc_freqs:
            for word in doc:
                nd[word] += 1

        for word, freq in nd.items():
            model.idf[word] = math.log(1.0 + (model.corpus_size - freq + 0.5) / (freq + 0.5))

        self._bm25_model = model
        self._dirty = False

    def search(
        self,
        query: str,
        top_k: int = 10,
        status: str | None = None,
        note_path: str | None = None,
    ) -> list[BM25SearchResult]:
        """
        Execute BM25 lexical search returning top-k scoring chunks.

        Only matches with strictly positive scores (containing at least one query term)
        are returned, sorted descending by score with deterministic tie-breaking.

        Args:
            query: Keyword query string.
            top_k: Maximum number of results to return.
            status: Optional note status filter (e.g. 'draft', 'reviewed').
            note_path: Optional note path filter.

        Returns:
            List of BM25SearchResult models sorted by relevance score.
        """
        if top_k <= 0 or not query or not query.strip():
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        with self._lock:
            if not self._chunks:
                return []

            if self._dirty or self._bm25_model is None:
                self._rebuild_model()

            if self._bm25_model is None or not self._chunk_ids_order:
                return []

            scores = self._bm25_model.get_scores(tokens)

            candidates: list[BM25SearchResult] = []
            for i, score_val in enumerate(scores):
                score = float(score_val)
                if score <= 0.0 or math.isnan(score):
                    continue

                chunk_id = self._chunk_ids_order[i]
                chunk = self._chunks.get(chunk_id)
                if chunk is None:
                    continue

                if note_path is not None and chunk.note_path != note_path:
                    continue

                if status is not None and chunk.metadata.get("status") != status:
                    continue

                candidates.append(
                    BM25SearchResult(
                        id=chunk.id,
                        note_path=chunk.note_path,
                        score=score,
                        content=chunk.content,
                        header_path=chunk.header_path,
                        metadata=dict(chunk.metadata),
                    )
                )

            # Deterministic sorting: score descending, then chunk id ascending
            candidates.sort(key=lambda r: (-r.score, r.id))
            return candidates[:top_k]


BM25 = BM25Index
