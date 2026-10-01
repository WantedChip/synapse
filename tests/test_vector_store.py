"""Unit tests for Sentence-Transformers Embedder and LanceDB Vector Store."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from synapse.indexer.chunker import chunk_markdown
from synapse.indexer.embedder import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MODEL_NAME,
    Embedder,
    LocalEmbedder,
    get_optimal_device,
    resolve_cache_folder,
)
from synapse.models import MarkdownChunk
from synapse.storage.vector import (
    ChunkRecord,
    LanceVectorStore,
    VectorSearchResult,
    VectorStore,
    get_chunks_schema,
)


def mock_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic, fast mock embedder generating 8-dimensional unit vectors."""
    vectors: list[list[float]] = []
    for text in texts:
        # Deterministic pseudo-embedding based on hash of text
        h = abs(hash(text))
        raw = [float((h >> (i * 4)) & 0xF) + 1.0 for i in range(8)]
        norm = math.sqrt(sum(x * x for x in raw))
        vectors.append([x / norm for x in raw])
    return vectors


# ============================================================================
# Embedder Unit Tests
# ============================================================================


class TestLocalEmbedder:
    """Tests for LocalEmbedder and sentence-transformers integration."""

    def test_optimal_device_detection(self) -> None:
        """Verify device detection returns a valid device string."""
        device = get_optimal_device()
        assert device in {"cpu", "cuda", "mps"}

    def test_resolve_cache_folder(self, tmp_path: Path) -> None:
        """Verify cache folder expansion and creation."""
        assert resolve_cache_folder(None) is None

        custom_cache = tmp_path / "custom_hf_cache"
        resolved = resolve_cache_folder(custom_cache)
        assert resolved is not None
        assert resolved.exists()
        assert resolved == custom_cache.resolve()

    def test_embedder_initialization_defaults(self) -> None:
        """Verify default configuration values."""
        embedder = LocalEmbedder()
        assert embedder.model_name == DEFAULT_MODEL_NAME
        assert embedder.dimension == DEFAULT_EMBEDDING_DIM
        assert embedder.cache_folder is None
        assert embedder.device in {"cpu", "cuda", "mps"}
        assert embedder._model is None

    def test_embedder_dependency_injection(self) -> None:
        """Verify dependency injection via embed_fn skips model loading."""
        embedder = LocalEmbedder(dimension=8, embed_fn=mock_embed_fn)
        assert embedder.model is None  # Never loaded

        query_vec = embedder.embed_query("vault search")
        assert len(query_vec) == 8
        assert isinstance(query_vec[0], float)

    def test_embed_batch_empty(self) -> None:
        """Verify empty batch returns empty list."""
        embedder = LocalEmbedder(dimension=8, embed_fn=mock_embed_fn)
        assert embedder.embed_batch([]) == []

    def test_embed_batch_with_texts(self) -> None:
        """Verify batch embedding produces consistent dimensions."""
        embedder = LocalEmbedder(dimension=8, embed_fn=mock_embed_fn)
        texts = ["first text", "second text", "third text"]
        vectors = embedder.embed_batch(texts)
        assert len(vectors) == 3
        for vec in vectors:
            assert len(vec) == 8

    def test_embed_chunks_populates_embedding(self) -> None:
        """Verify embed_chunks populates chunk.embedding in-place."""
        embedder = LocalEmbedder(dimension=8, embed_fn=mock_embed_fn)
        chunks = [
            MarkdownChunk(
                id="doc#0",
                note_path="doc.md",
                chunk_index=0,
                content="First chunk content",
            ),
            MarkdownChunk(
                id="doc#1",
                note_path="doc.md",
                chunk_index=1,
                content="Second chunk content",
            ),
        ]
        assert chunks[0].embedding is None
        assert chunks[1].embedding is None

        returned = embedder.embed_chunks(chunks)
        assert returned is chunks
        assert chunks[0].embedding is not None
        assert len(chunks[0].embedding) == 8
        assert chunks[1].embedding is not None
        assert len(chunks[1].embedding) == 8

    def test_embed_chunks_empty(self) -> None:
        """Verify embed_chunks on empty list returns empty list."""
        embedder = LocalEmbedder(dimension=8, embed_fn=mock_embed_fn)
        assert embedder.embed_chunks([]) == []

    def test_embed_query_empty_fallback(self) -> None:
        """Verify empty query fallback."""

        def empty_fn(texts: list[str]) -> list[list[float]]:
            return []

        embedder = LocalEmbedder(dimension=8, embed_fn=empty_fn)
        vec = embedder.embed_query("test")
        assert vec == [0.0] * 8

    def test_model_lazy_loading_with_mock(self) -> None:
        """Verify lazy loading behavior when no embed_fn is passed."""
        embedder = LocalEmbedder(model_name="test-model", dimension=16)
        assert embedder._model is None

        mock_st = MagicMock()
        mock_st.get_sentence_embedding_dimension.return_value = 16
        mock_st.encode.return_value = [[0.1] * 16]

        with patch("sentence_transformers.SentenceTransformer", return_value=mock_st) as mock_cls:
            vec = embedder.embed_query("test query")
            assert mock_cls.called
            assert len(vec) == 16
            assert embedder._model is mock_st


# ============================================================================
# Vector Store Unit Tests
# ============================================================================


class TestLanceVectorStore:
    """Tests for LanceVectorStore and schema management."""

    @pytest.fixture
    def store(self, tmp_path: Path) -> LanceVectorStore:
        """Provide a test LanceVectorStore with dimension=8 in a temporary directory."""
        return LanceVectorStore(
            database_dir=tmp_path / "store",
            table_name="test_chunks",
            dimension=8,
        )

    def test_schema_definition(self) -> None:
        """Verify PyArrow schema contains all 8 required fields."""
        schema = get_chunks_schema(dimension=8)
        field_names = schema.names
        assert field_names == [
            "id",
            "note_path",
            "header_path",
            "content",
            "vector",
            "tags",
            "status",
            "mtime",
        ]
        assert schema.field("id").type == "string"
        assert schema.field("header_path").nullable is True
        assert schema.field("vector").type.list_size == 8

    def test_initialization_with_db_path(self, tmp_path: Path) -> None:
        """Verify direct db_path parameter."""
        custom_db = tmp_path / "custom_lancedb"
        store = LanceVectorStore(db_path=custom_db, dimension=4)
        assert store.db_path == custom_db.resolve()
        assert store.count() == 0

    def test_initialization_with_default_path(self) -> None:
        """Verify default database_dir resolution without crashing."""
        with patch.object(Path, "home", return_value=Path("/tmp/fake_home")):
            with patch("lancedb.connect") as mock_connect:
                mock_db = MagicMock()
                mock_connect.return_value = mock_db
                store = LanceVectorStore()
                assert store.dimension == DEFAULT_EMBEDDING_DIM
                assert mock_connect.called

    def test_upsert_chunk_records(self, store: LanceVectorStore) -> None:
        """Verify upserting ChunkRecord objects."""
        records = [
            ChunkRecord(
                id="note1#0",
                note_path="notes/note1.md",
                header_path="Introduction",
                content="Hello world content",
                vector=[0.1] * 8,
                tags=["research", "ai"],
                status="draft",
                mtime=1700000000.0,
            ),
            ChunkRecord(
                id="note1#1",
                note_path="notes/note1.md",
                header_path="Conclusion",
                content="Concluding thoughts",
                vector=[0.2] * 8,
                tags=["research"],
                status="draft",
                mtime=1700000000.0,
            ),
        ]
        inserted = store.upsert_note_chunks("notes/note1.md", records)
        assert inserted == 2
        assert store.count() == 2

    def test_upsert_markdown_chunks(self, store: LanceVectorStore) -> None:
        """Verify upserting MarkdownChunk domain models."""
        chunks = [
            MarkdownChunk(
                id="doc#0",
                note_path="docs/spec.md",
                chunk_index=0,
                content="Specification preamble",
                header="Overview",
                metadata={"frontmatter_tags": ["spec", "v1"], "status": "reviewed", "mtime": 123.0},
                embedding=[0.3] * 8,
            )
        ]
        inserted = store.upsert_note_chunks("docs/spec.md", chunks)
        assert inserted == 1
        assert store.count() == 1

        rec = store.get_by_id("doc#0")
        assert rec is not None
        assert rec.id == "doc#0"
        assert rec.header_path == "Overview"
        assert rec.tags == ["spec", "v1"]
        assert rec.status == "reviewed"
        assert rec.mtime == 123.0

    def test_upsert_dictionaries(self, store: LanceVectorStore) -> None:
        """Verify upserting raw dictionaries."""
        dict_chunks: list[dict[str, Any]] = [
            {
                "id": "dict#0",
                "header_path": None,
                "content": "Raw dict chunk",
                "vector": [0.4] * 8,
                "tags": ["dict"],
                "status": "draft",
            }
        ]
        inserted = store.upsert_note_chunks("dict_note.md", dict_chunks, mtime=555.0)
        assert inserted == 1
        assert store.count() == 1

        rec = store.get_by_id("dict#0")
        assert rec is not None
        assert rec.mtime == 555.0
        assert rec.header_path is None

    def test_upsert_replaces_existing_chunks_without_duplicates(
        self, store: LanceVectorStore
    ) -> None:
        """Verify that re-indexing a note replaces old chunks and prevents orphan accumulation."""
        initial_chunks = [
            ChunkRecord(
                id="noteA#0",
                note_path="noteA.md",
                header_path="Section 1",
                content="Old section 1",
                vector=[0.1] * 8,
            ),
            ChunkRecord(
                id="noteA#1",
                note_path="noteA.md",
                header_path="Section 2",
                content="Old section 2",
                vector=[0.2] * 8,
            ),
            ChunkRecord(
                id="noteA#2",
                note_path="noteA.md",
                header_path="Section 3",
                content="Old section 3",
                vector=[0.3] * 8,
            ),
        ]
        store.upsert_note_chunks("noteA.md", initial_chunks)
        assert store.count() == 3

        # Note updated: Section 2 and 3 removed, only Section 1 updated
        updated_chunks = [
            ChunkRecord(
                id="noteA#0",
                note_path="noteA.md",
                header_path="Section 1",
                content="Updated section 1",
                vector=[0.5] * 8,
            )
        ]
        store.upsert_note_chunks("noteA.md", updated_chunks)
        assert store.count() == 1

        rec = store.get_by_id("noteA#0")
        assert rec is not None
        assert rec.content == "Updated section 1"
        assert store.get_by_id("noteA#1") is None
        assert store.get_by_id("noteA#2") is None

    def test_upsert_empty_purges_note(self, store: LanceVectorStore) -> None:
        """Verify upserting an empty chunk list deletes all note chunks."""
        store.upsert_note_chunks(
            "temp.md",
            [
                ChunkRecord(
                    id="t#0",
                    note_path="temp.md",
                    content="Content",
                    vector=[0.1] * 8,
                )
            ],
        )
        assert store.count() == 1

        store.upsert_note_chunks("temp.md", [])
        assert store.count() == 0

    def test_delete_by_note_path_with_special_characters(self, store: LanceVectorStore) -> None:
        """Verify deleting notes whose paths contain apostrophes or spaces."""
        complex_path = "vault/bob's notes/math & science.md"
        store.upsert_note_chunks(
            complex_path,
            [
                ChunkRecord(
                    id="c#0",
                    note_path=complex_path,
                    content="Complex note content",
                    vector=[0.1] * 8,
                )
            ],
        )
        assert store.count() == 1

        store.delete_by_note_path(complex_path)
        assert store.count() == 0

    def test_delete_by_id(self, store: LanceVectorStore) -> None:
        """Verify single chunk deletion by ID."""
        records = [
            ChunkRecord(id="chunk-1", note_path="doc.md", content="C1", vector=[0.1] * 8),
            ChunkRecord(id="chunk-2", note_path="doc.md", content="C2", vector=[0.2] * 8),
        ]
        store.upsert_note_chunks("doc.md", records)
        assert store.count() == 2

        store.delete_by_id("chunk-1")
        assert store.count() == 1
        assert store.get_by_id("chunk-1") is None
        assert store.get_by_id("chunk-2") is not None

    def test_upsert_validation_errors(self, store: LanceVectorStore) -> None:
        """Verify dimension mismatch and missing embedding raise ValueErrors."""
        # Dimension mismatch in ChunkRecord
        bad_dim_record = ChunkRecord(
            id="bad#1",
            note_path="bad.md",
            content="Bad",
            vector=[0.1] * 4,  # Expected 8
        )
        with pytest.raises(ValueError, match="dimension mismatch"):
            store.upsert_note_chunks("bad.md", [bad_dim_record])

        # Missing embedding on MarkdownChunk
        missing_emb_chunk = MarkdownChunk(
            id="bad#2",
            note_path="bad.md",
            chunk_index=0,
            content="Missing embedding",
            embedding=None,
        )
        with pytest.raises(ValueError, match="does not have an embedding"):
            store.upsert_note_chunks("bad.md", [missing_emb_chunk])

        # Unsupported type
        with pytest.raises(TypeError, match="Unsupported chunk type"):
            store.upsert_note_chunks("bad.md", [12345])  # type: ignore[list-item]

    def test_vector_similarity_search(self, store: LanceVectorStore) -> None:
        """Verify vector query returns top-k nearest chunks with valid distances."""
        # Insert 3 chunks with distinct vectors
        v1 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        v2 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        v3 = [0.7071, 0.7071, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        store.upsert_note_chunks(
            "vectors.md",
            [
                ChunkRecord(id="v1", note_path="vectors.md", content="Pure X", vector=v1),
                ChunkRecord(id="v2", note_path="vectors.md", content="Pure Y", vector=v2),
                ChunkRecord(id="v3", note_path="vectors.md", content="Diagonal", vector=v3),
            ],
        )

        # Query aligned with v1
        results = store.search(v1, limit=2)
        assert len(results) == 2
        assert isinstance(results[0], VectorSearchResult)
        assert results[0].id == "v1"
        assert pytest.approx(results[0].distance, abs=1e-4) == 0.0
        assert pytest.approx(results[0].score, abs=1e-4) == 1.0

        # Second nearest should be v3 (diagonal)
        assert results[1].id == "v3"
        assert results[1].distance > 0.0
        assert results[1].score < 1.0

    def test_search_on_empty_table(self, store: LanceVectorStore) -> None:
        """Verify search on empty table returns empty list."""
        results = store.search([0.1] * 8, limit=5)
        assert results == []

    def test_search_dimension_mismatch(self, store: LanceVectorStore) -> None:
        """Verify search with wrong query vector length raises ValueError."""
        with pytest.raises(ValueError, match="dimension mismatch"):
            store.search([0.1] * 4)

    def test_search_with_filters(self, store: LanceVectorStore) -> None:
        """Verify search with note_path and status filters."""
        store.upsert_note_chunks(
            "note_a.md",
            [
                ChunkRecord(
                    id="a#1",
                    note_path="note_a.md",
                    content="Alpha",
                    vector=[0.1] * 8,
                    status="draft",
                )
            ],
        )
        store.upsert_note_chunks(
            "note_b.md",
            [
                ChunkRecord(
                    id="b#1",
                    note_path="note_b.md",
                    content="Beta",
                    vector=[0.1] * 8,
                    status="reviewed",
                )
            ],
        )

        res_a = store.search([0.1] * 8, note_path="note_a.md")
        assert len(res_a) == 1
        assert res_a[0].id == "a#1"

        res_reviewed = store.search([0.1] * 8, status="reviewed")
        assert len(res_reviewed) == 1
        assert res_reviewed[0].id == "b#1"

    def test_get_by_note_path(self, store: LanceVectorStore) -> None:
        """Verify fetching all chunks for a note."""
        store.upsert_note_chunks(
            "batch.md",
            [
                ChunkRecord(id="b#1", note_path="batch.md", content="C1", vector=[0.1] * 8),
                ChunkRecord(id="b#2", note_path="batch.md", content="C2", vector=[0.2] * 8),
            ],
        )
        chunks = store.get_by_note_path("batch.md")
        assert len(chunks) == 2
        chunk_ids = {c.id for c in chunks}
        assert chunk_ids == {"b#1", "b#2"}

        assert store.get_by_note_path("nonexistent.md") == []

    def test_clear_table(self, store: LanceVectorStore) -> None:
        """Verify clear() wipes table data while preserving schema."""
        store.upsert_note_chunks(
            "clear.md",
            [ChunkRecord(id="c#1", note_path="clear.md", content="C", vector=[0.1] * 8)],
        )
        assert store.count() == 1

        store.clear()
        assert store.count() == 0

        # Table is still functional after clear
        store.upsert_note_chunks(
            "clear.md",
            [ChunkRecord(id="c#2", note_path="clear.md", content="C2", vector=[0.2] * 8)],
        )
        assert store.count() == 1


# ============================================================================
# End-to-End Pipeline Integration Test
# ============================================================================


def test_chunker_embedder_vector_store_pipeline(tmp_path: Path) -> None:
    """Verify complete indexing pipeline: Chunker -> Embedder -> VectorStore -> Search."""
    markdown_content = """---
tags: [architecture, search]
status: reviewed
---

# Synapse Architecture

Synapse is a local-first memory sidecar for Obsidian vaults.

## Vector Retrieval

LanceDB provides fast embedded vector search without external daemons.

## Conflict Resolution

Git branches manage multi-agent concurrent writes safely.
"""

    # 1. Chunk markdown
    chunks = chunk_markdown(markdown_content, note_path="docs/arch.md")
    assert len(chunks) >= 3

    # 2. Embed chunks using injected fast embedder
    embedder = Embedder(dimension=8, embed_fn=mock_embed_fn)
    embedded_chunks = embedder.embed_chunks(chunks)
    for c in embedded_chunks:
        assert c.embedding is not None
        assert len(c.embedding) == 8

    # 3. Store in LanceDB
    store = VectorStore(database_dir=tmp_path / "e2e_db", dimension=8)
    inserted = store.upsert_note_chunks("docs/arch.md", embedded_chunks, mtime=1700000000.0)
    assert inserted == len(embedded_chunks)
    assert store.count() == len(embedded_chunks)

    # 4. Search with query embedding
    query_vec = embedder.embed_query("LanceDB embedded vector search")
    hits = store.search(query_vec, limit=2)
    assert len(hits) == 2
    assert hits[0].note_path == "docs/arch.md"
    assert hits[0].score >= hits[1].score
    assert hits[0].distance <= hits[1].distance
