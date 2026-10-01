"""Unit and integration tests for BM25 lexical indexing and Reciprocal Rank Fusion."""

from __future__ import annotations

import tempfile
from collections.abc import Generator

import pytest

from synapse.indexer.embedder import LocalEmbedder
from synapse.models import MarkdownChunk
from synapse.retrieval.bm25 import (
    BM25,
    BM25ChunkRecord,
    BM25Index,
    BM25SearchResult,
    extract_searchable_tokens,
    tokenize,
)
from synapse.retrieval.hybrid import (
    DEFAULT_RRF_K,
    HybridRetriever,
    HybridSearchResult,
    hybrid_search,
    reciprocal_rank_fusion,
)
from synapse.storage.vector import ChunkRecord, LanceVectorStore, VectorSearchResult

# ---------------------------------------------------------------------------
# Fixtures & Helpers
# ---------------------------------------------------------------------------


def deterministic_embed(texts: list[str]) -> list[list[float]]:
    """Generate fixed-dimension (8-dim) deterministic test embeddings based on char hashes."""
    results: list[list[float]] = []
    for text in texts:
        vec = [0.0] * 8
        for i, char in enumerate(text.lower()):
            vec[i % 8] += (ord(char) % 10) / 10.0
        # Normalize vector magnitude
        norm = sum(x * x for x in vec) ** 0.5
        if norm > 0:
            vec = [x / norm for x in vec]
        results.append(vec)
    return results


@pytest.fixture
def mock_embedder() -> LocalEmbedder:
    """Fixture providing an embedder with deterministic embedding injection."""
    return LocalEmbedder(dimension=8, embed_fn=deterministic_embed)


@pytest.fixture
def temp_vector_store() -> Generator[LanceVectorStore, None, None]:
    """Fixture providing a temporary LanceDB vector store."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = LanceVectorStore(database_dir=tmp_dir, dimension=8)
        yield store


# ---------------------------------------------------------------------------
# 1. BM25 Tokenizer & Text Extraction Tests
# ---------------------------------------------------------------------------


def test_tokenize_basic() -> None:
    """Verify lowercasing, punctuation stripping, and word boundary tokenization."""
    text = "Hello, World! This is a test of zero-ops BM25 indexing."
    tokens = tokenize(text)
    assert tokens == [
        "hello",
        "world",
        "this",
        "is",
        "a",
        "test",
        "of",
        "zero",
        "ops",
        "bm25",
        "indexing",
    ]


def test_tokenize_stopword_retention() -> None:
    """Verify that stopwords are retained for exact phrase and keyword queries."""
    phrase = "to be or not to be"
    tokens = tokenize(phrase)
    assert tokens == ["to", "be", "or", "not", "to", "be"]


def test_tokenize_symbols_and_wikilinks() -> None:
    """Verify tokenization of wikilinks, tags, versions, and code symbols."""
    text = "Check [[Architecture]] and #dev-sync with version v0.2.0 in func_call()."
    tokens = tokenize(text)
    assert "architecture" in tokens
    assert "dev" in tokens
    assert "sync" in tokens
    assert "v0" in tokens
    assert "2" in tokens
    assert "0" in tokens
    assert "func_call" in tokens


def test_tokenize_empty_and_whitespace() -> None:
    """Verify that empty, None, or whitespace-only strings return empty token lists."""
    assert tokenize("") == []
    assert tokenize("   \n\t  ") == []
    assert tokenize("!@#$%^&*()_+=-{}[]:;'\"<>,.?/") == []


def test_extract_searchable_tokens() -> None:
    """Verify searchable tokens combine path, header, title, tags, and content."""
    tokens = extract_searchable_tokens(
        content="BM25 scoring engine for keyword search.",
        header_path="Architecture > Retrieval",
        note_path="notes/retrieval_spec.md",
        metadata={
            "title": "Retrieval Specification",
            "tags": ["search", "indexing"],
        },
    )
    assert "retrieval_spec" in tokens
    assert "retrieval" in tokens
    assert "architecture" in tokens
    assert "specification" in tokens
    assert "search" in tokens
    assert "indexing" in tokens
    assert "bm25" in tokens


# ---------------------------------------------------------------------------
# 2. BM25 Index Unit Tests
# ---------------------------------------------------------------------------


def test_bm25_empty_index_search() -> None:
    """Searching an empty BM25 index returns an empty list."""
    assert BM25 is BM25Index
    index = BM25()
    assert index.count() == 0
    assert len(index) == 0
    assert index.search("anything") == []


def test_bm25_unseen_tokens() -> None:
    """Querying tokens not present in any indexed document returns an empty list."""
    index = BM25Index()
    index.add_chunk(
        {
            "id": "c1",
            "note_path": "note1.md",
            "content": "Python async programming with Starlette.",
        }
    )
    assert index.search("quantum teleportation") == []


def test_bm25_empty_query_and_invalid_top_k() -> None:
    """Empty query string or non-positive top_k returns an empty list."""
    index = BM25Index()
    index.add_chunk(
        {
            "id": "c1",
            "note_path": "note1.md",
            "content": "Python async programming.",
        }
    )
    assert index.search("") == []
    assert index.search("   ") == []
    assert index.search("python", top_k=0) == []
    assert index.search("python", top_k=-5) == []


def test_bm25_add_chunks_various_types() -> None:
    """Verify adding chunks from MarkdownChunk, ChunkRecord, BM25ChunkRecord, and dict."""
    index = BM25Index()

    # 1. Dict
    index.add_chunk(
        {
            "id": "c1",
            "note_path": "a.md",
            "content": "Alpha document text.",
            "header_path": "Intro",
            "tags": ["alpha"],
            "status": "reviewed",
        }
    )

    # 2. MarkdownChunk
    chunk_md = MarkdownChunk(
        id="c2",
        note_path="b.md",
        chunk_index=0,
        content="Beta document text with unique term xylophone.",
        header="Details",
        metadata={"tags": ["beta"], "status": "draft"},
    )
    index.add_chunk(chunk_md)

    # 3. ChunkRecord
    chunk_rec = ChunkRecord(
        id="c3",
        note_path="c.md",
        header_path="Summary",
        content="Gamma document text with unique term zephyr.",
        vector=[0.1] * 8,
        tags=["gamma"],
        status="reviewed",
    )
    index.add_chunk(chunk_rec)

    # 4. BM25ChunkRecord
    chunk_bm25 = BM25ChunkRecord(
        id="c4",
        note_path="d.md",
        content="Delta document text with unique term quasar.",
        header_path="Conclusion",
        metadata={"status": "draft"},
    )
    index.add_chunk(chunk_bm25)

    assert index.count() == 4

    # Search for xylophone
    res_xyl = index.search("xylophone")
    assert len(res_xyl) == 1
    assert res_xyl[0].id == "c2"
    assert res_xyl[0].note_path == "b.md"
    assert res_xyl[0].score > 0.0

    # Search for zephyr
    res_zep = index.search("zephyr")
    assert len(res_zep) == 1
    assert res_zep[0].id == "c3"

    # Search for quasar
    res_qua = index.search("quasar")
    assert len(res_qua) == 1
    assert res_qua[0].id == "c4"


def test_bm25_exact_keyword_and_term_frequency() -> None:
    """Verify that chunks with higher term frequency receive higher BM25 scores."""
    index = BM25Index()
    index.add_chunks(
        [
            {
                "id": "c_low",
                "note_path": "low.md",
                "content": "The database is fast and reliable.",
            },
            {
                "id": "c_high",
                "note_path": "high.md",
                "content": (
                    "Database optimization for high performance database queries database engine."
                ),
            },
        ]
    )

    results = index.search("database", top_k=5)
    assert len(results) == 2
    assert results[0].id == "c_high"
    assert results[1].id == "c_low"
    assert results[0].score > results[1].score


def test_bm25_matches_note_title_and_header() -> None:
    """Verify that BM25 matches note titles, paths, and headers even if absent from body."""
    index = BM25Index()
    index.add_chunks(
        [
            {
                "id": "c1",
                "note_path": "architecture/storage_engine.md",
                "content": "Implements persistent key-value mechanics.",
                "header_path": "LanceDB Integration",
            },
            {
                "id": "c2",
                "note_path": "overview.md",
                "content": "General introductory documentation.",
                "header_path": "System Architecture",
            },
        ]
    )

    # Search by header term "lancedb"
    res_header = index.search("lancedb")
    assert len(res_header) == 1
    assert res_header[0].id == "c1"

    # Search by path term "storage_engine"
    res_path = index.search("storage_engine")
    assert len(res_path) == 1
    assert res_path[0].id == "c1"

    # Search by header term "architecture"
    res_arch = index.search("architecture")
    assert len(res_arch) == 2


def test_bm25_single_doc_corpus_positive_score() -> None:
    """Verify single-document corpus produces positive scores (no ATIRE negative IDF bug)."""
    index = BM25Index()
    index.add_chunk(
        {
            "id": "single",
            "note_path": "sole.md",
            "content": "Singular document content.",
        }
    )
    results = index.search("singular")
    assert len(results) == 1
    assert results[0].score > 0.0


def test_bm25_empty_text_chunks_safe() -> None:
    """Verify corpus with empty chunks does not trigger ZeroDivisionError or NaNs."""
    index = BM25Index()
    index.add_chunks(
        [
            {"id": "empty1", "note_path": "e1.md", "content": ""},
            {"id": "empty2", "note_path": "e2.md", "content": "   "},
            {"id": "valid", "note_path": "v.md", "content": "Valid searchable text."},
        ]
    )
    assert index.search("nonexistent") == []
    res = index.search("valid")
    assert len(res) == 1
    assert res[0].id == "valid"
    assert res[0].score > 0.0


def test_bm25_filtering_status_and_path() -> None:
    """Verify filtering by note_path and status."""
    index = BM25Index()
    index.add_chunks(
        [
            {
                "id": "c1",
                "note_path": "folder/note1.md",
                "content": "Common keyword search target.",
                "status": "draft",
            },
            {
                "id": "c2",
                "note_path": "folder/note2.md",
                "content": "Common keyword search target.",
                "status": "reviewed",
            },
        ]
    )

    # Filter by note_path
    res_path = index.search("common", note_path="folder/note1.md")
    assert len(res_path) == 1
    assert res_path[0].id == "c1"

    # Filter by status
    res_status = index.search("common", status="reviewed")
    assert len(res_status) == 1
    assert res_status[0].id == "c2"


def test_bm25_update_and_removal() -> None:
    """Verify updating a chunk in-place, removing single chunks, and removing note chunks."""
    index = BM25Index()
    index.add_chunks(
        [
            {
                "id": "c1",
                "note_path": "noteA.md",
                "content": "First version with apple.",
            },
            {
                "id": "c2",
                "note_path": "noteA.md",
                "content": "Second chunk with banana.",
            },
            {
                "id": "c3",
                "note_path": "noteB.md",
                "content": "Third chunk with cherry.",
            },
        ]
    )
    assert index.count() == 3

    # Update c1 with new content
    index.add_chunk(
        {
            "id": "c1",
            "note_path": "noteA.md",
            "content": "Updated version with apricot replacing prior fruit.",
        }
    )
    assert index.count() == 3
    assert index.search("apple") == []
    assert len(index.search("apricot")) == 1

    # Remove single chunk c3
    assert index.remove_chunk("c3") is True
    assert index.remove_chunk("c3") is False
    assert index.count() == 2
    assert index.search("cherry") == []

    # Remove all chunks for noteA.md
    removed_count = index.remove_note_chunks("noteA.md")
    assert removed_count == 2
    assert index.count() == 0
    assert index.search("apricot") == []
    assert index.search("banana") == []


def test_bm25_clear_and_get() -> None:
    """Verify get_by_id, get_by_note_path, and clear()."""
    index = BM25Index()
    index.add_chunks(
        [
            {"id": "c1", "note_path": "n.md", "content": "Text 1"},
            {"id": "c2", "note_path": "n.md", "content": "Text 2"},
        ]
    )
    assert index.get_by_id("c1") is not None
    assert index.get_by_id("c1").content == "Text 1"  # type: ignore
    assert index.get_by_id("c999") is None

    chunks_n = index.get_by_note_path("n.md")
    assert len(chunks_n) == 2

    index.clear()
    assert index.count() == 0
    assert index.get_by_id("c1") is None
    assert index.get_by_note_path("n.md") == []


# ---------------------------------------------------------------------------
# 3. Reciprocal Rank Fusion (RRF) Unit Tests
# ---------------------------------------------------------------------------


def test_rrf_both_empty() -> None:
    """Fusing empty or None result lists returns empty list."""
    assert reciprocal_rank_fusion(None, None) == []
    assert reciprocal_rank_fusion([], []) == []


def test_rrf_pure_vector() -> None:
    """Pure vector search fusion: normalized scores in [0, 1] with correct rank order."""
    vector_results = [
        VectorSearchResult(
            id="v1",
            note_path="v1.md",
            content="Vector top hit",
            distance=0.1,
            score=0.9,
        ),
        VectorSearchResult(
            id="v2",
            note_path="v2.md",
            content="Vector second hit",
            distance=0.3,
            score=0.7,
        ),
    ]

    fused = reciprocal_rank_fusion(vector_results=vector_results, bm25_results=None, rrf_k=60)
    assert len(fused) == 2
    assert fused[0].id == "v1"
    assert fused[0].vector_rank == 1
    assert fused[0].bm25_rank is None
    assert fused[0].vector_score == 0.9
    assert fused[0].bm25_score is None

    # Rank 1 candidate normalized against pure vector max theoretical score gets 1.0
    assert pytest.approx(fused[0].score, 1e-5) == 1.0

    # Rank 2 candidate: (1/62) / (1/61) = 61/62 ~ 0.98387
    expected_v2_norm = (1.0 / 62.0) / (1.0 / 61.0)
    assert pytest.approx(fused[1].score, 1e-5) == expected_v2_norm


def test_rrf_pure_bm25() -> None:
    """Pure BM25 search fusion: normalized scores in [0, 1] with correct rank order."""
    bm25_results = [
        BM25SearchResult(
            id="b1",
            note_path="b1.md",
            score=4.5,
            content="BM25 top hit",
        ),
        BM25SearchResult(
            id="b2",
            note_path="b2.md",
            score=2.1,
            content="BM25 second hit",
        ),
    ]

    fused = reciprocal_rank_fusion(vector_results=None, bm25_results=bm25_results, rrf_k=60)
    assert len(fused) == 2
    assert fused[0].id == "b1"
    assert fused[0].bm25_rank == 1
    assert fused[0].vector_rank is None
    assert pytest.approx(fused[0].score, 1e-5) == 1.0
    assert fused[1].id == "b2"
    assert fused[1].bm25_rank == 2


def test_rrf_disjoint_results() -> None:
    """Disjoint results from both channels are merged without dropping any candidates."""
    vector_results = [
        VectorSearchResult(
            id="v_only_1",
            note_path="v1.md",
            content="Vector exclusive 1",
            distance=0.1,
            score=0.9,
        ),
        VectorSearchResult(
            id="v_only_2",
            note_path="v2.md",
            content="Vector exclusive 2",
            distance=0.2,
            score=0.8,
        ),
    ]
    bm25_results = [
        BM25SearchResult(
            id="b_only_1",
            note_path="b1.md",
            score=5.0,
            content="BM25 exclusive 1",
        ),
        BM25SearchResult(
            id="b_only_2",
            note_path="b2.md",
            score=3.0,
            content="BM25 exclusive 2",
        ),
    ]

    fused = reciprocal_rank_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        rrf_k=60,
    )
    assert len(fused) == 4
    fused_ids = {r.id for r in fused}
    assert fused_ids == {"v_only_1", "v_only_2", "b_only_1", "b_only_2"}

    # Both rank 1 candidates in their respective channels receive equal raw score 1/61
    rank1_scores = [r.score for r in fused if r.id in ("v_only_1", "b_only_1")]
    assert pytest.approx(rank1_scores[0], 1e-5) == rank1_scores[1]


def test_rrf_overlapping_results_higher_score() -> None:
    """Candidates appearing in both channels receive higher score than single-channel candidates."""
    vector_results = [
        VectorSearchResult(
            id="shared_hit",
            note_path="shared.md",
            content="Matched by both channels",
            distance=0.2,
            score=0.8,
        ),
        VectorSearchResult(
            id="vector_only",
            note_path="v.md",
            content="Matched only by vector",
            distance=0.1,
            score=0.9,  # Higher raw similarity, but only 1 channel
        ),
    ]
    bm25_results = [
        BM25SearchResult(
            id="shared_hit",
            note_path="shared.md",
            score=3.0,
            content="Matched by both channels",
        ),
        BM25SearchResult(
            id="bm25_only",
            note_path="b.md",
            score=5.0,
            content="Matched only by BM25",
        ),
    ]

    fused = reciprocal_rank_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        rrf_k=60,
    )
    assert len(fused) == 3
    # Shared candidate is rank 1 in both, so it gets max score 1.0
    assert fused[0].id == "shared_hit"
    assert fused[0].vector_rank == 1
    assert fused[0].bm25_rank == 1
    assert pytest.approx(fused[0].score, 1e-5) == 1.0

    # Single-channel candidates have lower scores: rank 2 in single channel (1/62) / (2/61) ~ 0.4919
    expected_single_norm = (1.0 / 62.0) / (2.0 / 61.0)
    assert fused[1].id in ("vector_only", "bm25_only")
    assert pytest.approx(fused[1].score, 1e-5) == expected_single_norm


def test_rrf_custom_k_and_channel_weights() -> None:
    """Verify custom smoothing constant k and channel weighting multipliers."""
    vector_results = [
        VectorSearchResult(
            id="c_vec",
            note_path="v.md",
            content="Vector content",
            distance=0.1,
            score=0.9,
        ),
    ]
    bm25_results = [
        BM25SearchResult(
            id="c_bm25",
            note_path="b.md",
            score=4.0,
            content="BM25 content",
        ),
    ]

    # With vector_weight=2.0 and bm25_weight=1.0, vector candidate must rank higher
    fused_vec_bias = reciprocal_rank_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        rrf_k=20,
        vector_weight=2.0,
        bm25_weight=1.0,
    )
    assert fused_vec_bias[0].id == "c_vec"
    assert fused_vec_bias[1].id == "c_bm25"
    assert fused_vec_bias[0].score > fused_vec_bias[1].score

    # With bm25_weight=3.0 and vector_weight=1.0, bm25 candidate must rank higher
    fused_bm25_bias = reciprocal_rank_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        rrf_k=20,
        vector_weight=1.0,
        bm25_weight=3.0,
    )
    assert fused_bm25_bias[0].id == "c_bm25"
    assert fused_bm25_bias[1].id == "c_vec"
    assert fused_bm25_bias[0].score > fused_bm25_bias[1].score


def test_rrf_top_k_truncation() -> None:
    """Verify that top_k restricts the number of returned fused candidates."""
    v_res = [
        VectorSearchResult(id=f"v{i}", note_path=f"v{i}.md", content="", distance=0.1, score=0.9)
        for i in range(10)
    ]
    b_res = [
        BM25SearchResult(id=f"b{i}", note_path=f"b{i}.md", content="", score=1.0) for i in range(10)
    ]

    fused = reciprocal_rank_fusion(v_res, b_res, top_k=5)
    assert len(fused) == 5


# ---------------------------------------------------------------------------
# 4. Unified Hybrid Search & HybridRetriever Integration Tests
# ---------------------------------------------------------------------------


def test_hybrid_search_end_to_end(
    temp_vector_store: LanceVectorStore,
    mock_embedder: LocalEmbedder,
) -> None:
    """
    End-to-end integration test querying both LanceDB and BM25Index simultaneously.
    """
    bm25_index = BM25Index()

    # Create 3 realistic sample notes
    chunks = [
        MarkdownChunk(
            id="c_git",
            note_path="notes/git_worktree.md",
            chunk_index=0,
            content=(
                "Isolated git worktree manager located at .synapse/worktree "
                "to prevent vault collisions."
            ),
            header="Git Worktree Architecture",
            metadata={"status": "reviewed", "tags": ["git", "worktree"]},
        ),
        MarkdownChunk(
            id="c_lancedb",
            note_path="notes/vector_storage.md",
            chunk_index=0,
            content="LanceDB embedded vector table manager for zero-ops local similarity search.",
            header="Vector Storage Engine",
            metadata={"status": "reviewed", "tags": ["lancedb", "vector"]},
        ),
        MarkdownChunk(
            id="c_graph",
            note_path="notes/graph_store.md",
            chunk_index=0,
            content=(
                "SQLite relational graph store with nodes and edges tables for wikilink traversal."
            ),
            header="Graph Store Engine",
            metadata={"status": "draft", "tags": ["sqlite", "graph"]},
        ),
    ]

    # Populate vector store with embeddings
    mock_embedder.embed_chunks(chunks)
    temp_vector_store.upsert_note_chunks("notes/git_worktree.md", [chunks[0]])
    temp_vector_store.upsert_note_chunks("notes/vector_storage.md", [chunks[1]])
    temp_vector_store.upsert_note_chunks("notes/graph_store.md", [chunks[2]])

    # Populate BM25 index
    bm25_index.add_chunks(chunks)

    # 1. Query matching both channels strongly: "LanceDB zero-ops vector storage"
    results = hybrid_search(
        query="LanceDB zero-ops vector storage",
        top_k=3,
        vector_store=temp_vector_store,
        bm25_index=bm25_index,
        embedder=mock_embedder,
    )
    assert len(results) >= 1
    assert results[0].id == "c_lancedb"
    assert results[0].vector_rank is not None
    assert results[0].bm25_rank is not None
    assert results[0].score > 0.5  # High score due to both channels agreeing

    # 2. Query matching an exact keyword present only in BM25: ".synapse/worktree"
    results_kw = hybrid_search(
        query="worktree",
        top_k=3,
        vector_store=temp_vector_store,
        bm25_index=bm25_index,
        embedder=mock_embedder,
    )
    assert len(results_kw) >= 1
    # c_git should rank high because of strong BM25 keyword match
    assert results_kw[0].id == "c_git"
    assert results_kw[0].bm25_rank == 1

    # 3. Filtering by status: only "draft"
    results_draft = hybrid_search(
        query="store engine",
        top_k=5,
        vector_store=temp_vector_store,
        bm25_index=bm25_index,
        embedder=mock_embedder,
        status="draft",
    )
    assert len(results_draft) == 1
    assert results_draft[0].id == "c_graph"


def test_hybrid_search_missing_embedder_raises() -> None:
    """Supplying vector_store without embedder raises ValueError."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = LanceVectorStore(database_dir=tmp_dir, dimension=8)
        with pytest.raises(ValueError, match="embedder instance must be provided"):
            hybrid_search(query="test", vector_store=store, embedder=None)


def test_hybrid_search_empty_queries() -> None:
    """Empty queries or non-positive top_k return empty lists."""
    assert hybrid_search("") == []
    assert hybrid_search("   ") == []
    assert hybrid_search("test", top_k=0) == []
    assert hybrid_search("test", top_k=-1) == []
    assert hybrid_search("test", vector_store=None, bm25_index=None) == []


def test_hybrid_retriever_class(
    temp_vector_store: LanceVectorStore,
    mock_embedder: LocalEmbedder,
) -> None:
    """Verify HybridRetriever class delegates search cleanly."""
    bm25 = BM25Index()
    chunk = MarkdownChunk(
        id="c1",
        note_path="doc.md",
        chunk_index=0,
        content="Retrieval Augmented Generation with local vault notes.",
    )
    mock_embedder.embed_chunks([chunk])
    temp_vector_store.upsert_note_chunks("doc.md", [chunk])
    bm25.add_chunk(chunk)

    retriever = HybridRetriever(
        vector_store=temp_vector_store,
        bm25_index=bm25,
        embedder=mock_embedder,
        rrf_k=DEFAULT_RRF_K,
    )

    results = retriever.search("vault notes", top_k=5)
    assert len(results) == 1
    assert isinstance(results[0], HybridSearchResult)
    assert results[0].id == "c1"
    assert results[0].content == chunk.content
    assert results[0].score > 0.0
