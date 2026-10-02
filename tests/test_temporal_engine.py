"""Unit and integration tests for temporal engine and supersedes linkage."""

from __future__ import annotations

import tempfile
from collections.abc import Generator, Iterator

import pytest

from synapse.graph.builder import GraphBuilder
from synapse.indexer.embedder import LocalEmbedder
from synapse.models import MarkdownChunk
from synapse.retrieval.bm25 import BM25Index
from synapse.retrieval.hybrid import HybridSearchResult, hybrid_search
from synapse.retrieval.rerank import (
    DEFAULT_TEMPORAL_SUPERSEDED_PENALTY,
    TEMPORAL_STATUS_WEIGHTS,
    apply_temporal_attenuation,
    calculate_temporal_attenuation,
    get_temporal_multiplier,
    graph_rerank,
    temporal_attenuation,
    temporal_rerank,
)
from synapse.storage.graph_store import SQLiteGraphStore
from synapse.storage.vector import LanceVectorStore


def deterministic_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic test embeddings based on char hashes."""
    results: list[list[float]] = []
    for text in texts:
        vec = [0.0] * 8
        for i, char in enumerate(text.lower()):
            vec[i % 8] += (ord(char) % 10) / 10.0
        norm = sum(x * x for x in vec) ** 0.5
        if norm > 0:
            vec = [x / norm for x in vec]
        results.append(vec)
    return results


@pytest.fixture
def mock_embedder() -> LocalEmbedder:
    """Fixture providing a mock embedder."""
    return LocalEmbedder(dimension=8, embed_fn=deterministic_embed)


@pytest.fixture
def memory_graph_store() -> Iterator[SQLiteGraphStore]:
    """In-memory SQLiteGraphStore for unit tests."""
    store = SQLiteGraphStore(db_path=":memory:")
    yield store
    store.close()


@pytest.fixture
def temp_vector_store() -> Generator[LanceVectorStore, None, None]:
    """Temporary LanceDB vector store."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = LanceVectorStore(database_dir=tmp_dir, dimension=8)
        yield store


# =============================================================================
# 1. Bidirectional Supersedes Linkage Tests
# =============================================================================


class TestSupersedesLinkage:
    """Validate bidirectional linkage in SQLite graph store when indexing supersedes relations."""

    def test_supersedes_creates_directed_edge(self, memory_graph_store: SQLiteGraphStore) -> None:
        """Indexing a note with supersedes creates a directed edge of type 'supersedes'."""
        builder = GraphBuilder(graph_store=memory_graph_store)

        builder.build_note(
            note_path="notes/auth_v1.md",
            content="# Auth Protocol v1\nInitial token-based authentication mechanism.",
        )
        builder.build_note(
            note_path="notes/auth_v2.md",
            content=(
                "---\n"
                "title: Auth Protocol v2\n"
                "supersedes: notes/auth_v1.md\n"
                "---\n"
                "# Auth Protocol v2\n"
                "Modernized JWT authentication replacing v1."
            ),
        )

        edges = memory_graph_store.get_all_edges(edge_type="supersedes")
        assert len(edges) == 1
        edge = edges[0]
        assert edge.source_id == "notes/auth_v2.md"
        assert edge.target_id == "notes/auth_v1.md"
        assert edge.type == "supersedes"
        assert edge.weight == 1.0

        # Outgoing from v2
        outgoing = memory_graph_store.get_outgoing_links("notes/auth_v2.md", edge_type="supersedes")
        assert len(outgoing) == 1
        assert outgoing[0].target_id == "notes/auth_v1.md"

        # Incoming backlink to v1
        incoming = memory_graph_store.get_incoming_backlinks(
            "notes/auth_v1.md", edge_type="supersedes"
        )
        assert len(incoming) == 1
        assert incoming[0].source_id == "notes/auth_v2.md"

    def test_supersedes_marks_target_as_superseded_in_sqlite(
        self, memory_graph_store: SQLiteGraphStore
    ) -> None:
        """Target note metadata in SQLite gets status='superseded' and superseded_by populated."""
        builder = GraphBuilder(graph_store=memory_graph_store)

        builder.build_note(
            note_path="notes/cache_v1.md",
            content="---\ntitle: Cache v1\nstatus: reviewed\n---\n# Cache v1\nIn-memory cache.",
        )

        node_v1_before = memory_graph_store.get_node("notes/cache_v1.md")
        assert node_v1_before is not None
        assert node_v1_before.status == "reviewed"
        assert node_v1_before.superseded_by is None

        # Build v2 which supersedes v1
        builder.build_note(
            note_path="notes/cache_v2.md",
            content=(
                "---\n"
                "id: cache-v2-id\n"
                "title: Cache v2\n"
                "supersedes: notes/cache_v1.md\n"
                "status: reviewed\n"
                "---\n"
                "# Cache v2\nDistributed Redis cache."
            ),
        )

        node_v1_after = memory_graph_store.get_node("notes/cache_v1.md")
        assert node_v1_after is not None
        assert node_v1_after.status == "superseded"
        assert node_v1_after.superseded_by == "cache-v2-id"
        assert node_v1_after.frontmatter.get("status") == "superseded"
        assert node_v1_after.frontmatter.get("superseded_by") == "cache-v2-id"

    def test_supersedes_by_wikilink_syntax(self, memory_graph_store: SQLiteGraphStore) -> None:
        """Wikilink syntax e.g. '[[target]]' in supersedes is parsed and resolved properly."""
        builder = GraphBuilder(
            graph_store=memory_graph_store,
            vault_files=["notes/api_v1.md", "notes/api_v2.md"],
        )

        builder.build_note(
            note_path="notes/api_v1.md",
            content="# API v1\nREST endpoints.",
        )
        builder.build_note(
            note_path="notes/api_v2.md",
            content=("---\ntitle: API v2\nsupersedes: '[[api_v1]]'\n---\n# API v2\nGraphQL API."),
        )

        v1_node = memory_graph_store.get_node("notes/api_v1.md")
        assert v1_node is not None
        assert v1_node.status == "superseded"
        assert v1_node.superseded_by == "notes/api_v2.md"

        supersedes_edges = memory_graph_store.get_outgoing_links(
            "notes/api_v2.md", edge_type="supersedes"
        )
        assert len(supersedes_edges) == 1
        assert supersedes_edges[0].target_id == "notes/api_v1.md"

    def test_supersedes_by_logical_frontmatter_id(
        self, memory_graph_store: SQLiteGraphStore
    ) -> None:
        """Target identified by frontmatter 'id' field is matched and marked superseded."""
        builder = GraphBuilder(graph_store=memory_graph_store)

        builder.build_note(
            note_path="notes/consensus_legacy.md",
            content=(
                "---\n"
                "id: consensus-raft-v1\n"
                "title: Raft Consensus\n"
                "status: reviewed\n"
                "---\n"
                "# Raft\nRaft implementation."
            ),
        )

        builder.build_note(
            note_path="notes/consensus_modern.md",
            content=(
                "---\n"
                "id: consensus-paxos-v2\n"
                "title: Paxos Consensus\n"
                "supersedes: consensus-raft-v1\n"
                "---\n"
                "# Paxos\nPaxos implementation."
            ),
        )

        legacy_node = memory_graph_store.get_node("notes/consensus_legacy.md")
        assert legacy_node is not None
        assert legacy_node.status == "superseded"
        assert legacy_node.superseded_by == "consensus-paxos-v2"

    def test_superseding_unindexed_target_creates_record_and_reconciles(
        self, memory_graph_store: SQLiteGraphStore
    ) -> None:
        """If superseding note is indexed first, target is pre-marked and preserved upon index."""
        builder = GraphBuilder(graph_store=memory_graph_store)

        # Index v2 first, pointing to not-yet-indexed v1
        builder.build_note(
            note_path="notes/v2.md",
            content=("---\nsupersedes: notes/v1.md\n---\n# Note v2"),
        )

        # Target node v1 should already exist in SQLite store marked as superseded
        v1_stub = memory_graph_store.get_node("notes/v1.md")
        assert v1_stub is not None
        assert v1_stub.status == "superseded"
        assert v1_stub.superseded_by == "notes/v2.md"

        # Now index v1 later with draft status; it must remain superseded
        builder.build_note(
            note_path="notes/v1.md",
            content="# Note v1\nLate arriving older note.",
        )
        v1_after = memory_graph_store.get_node("notes/v1.md")
        assert v1_after is not None
        assert v1_after.status == "superseded"
        assert v1_after.superseded_by == "notes/v2.md"

    def test_lineage_chain_and_helpers(self, memory_graph_store: SQLiteGraphStore) -> None:
        """Full supersession lineage chain v1 -> v2 -> v3 traverses correctly."""
        builder = GraphBuilder(graph_store=memory_graph_store)

        builder.build_note(
            note_path="notes/v1.md",
            content="---\nid: doc-v1\n---\n# v1",
        )
        builder.build_note(
            note_path="notes/v2.md",
            content="---\nid: doc-v2\nsupersedes: notes/v1.md\n---\n# v2",
        )
        builder.build_note(
            note_path="notes/v3.md",
            content="---\nid: doc-v3\nsupersedes: notes/v2.md\n---\n# v3",
        )

        # Helper queries
        v1_superseding = memory_graph_store.get_superseding_note("notes/v1.md")
        assert v1_superseding is not None
        assert v1_superseding.id == "notes/v2.md"

        v2_superseded = memory_graph_store.get_superseded_notes("notes/v2.md")
        assert len(v2_superseded) == 1
        assert v2_superseded[0].id == "notes/v1.md"

        v3_superseding = memory_graph_store.get_superseding_note("notes/v3.md")
        assert v3_superseding is None

        # Full lineage chain
        lineage = memory_graph_store.get_supersession_lineage("notes/v2.md")
        assert [n.id for n in lineage] == ["notes/v1.md", "notes/v2.md", "notes/v3.md"]


# =============================================================================
# 2. Temporal Attenuation Function Tests
# =============================================================================


class TestTemporalAttenuationFunction:
    """Validate mathematical properties of the temporal attenuation function."""

    def test_temporal_attenuation_constants_and_multipliers(self) -> None:
        """Verify defined constants and get_temporal_multiplier."""
        assert TEMPORAL_STATUS_WEIGHTS["reviewed"] == 1.0
        assert TEMPORAL_STATUS_WEIGHTS["draft"] == 0.8
        assert TEMPORAL_STATUS_WEIGHTS["superseded"] == 0.3
        assert DEFAULT_TEMPORAL_SUPERSEDED_PENALTY == 0.3

        assert get_temporal_multiplier("reviewed") == 1.0
        assert get_temporal_multiplier("draft") == 0.8
        assert get_temporal_multiplier("superseded") == 0.3

    def test_temporal_attenuation_status_formula(self) -> None:
        """
        Verify attenuation formula:
            Score_adj = Score_base * (1.0 if reviewed else 0.8 if draft else 0.3 if superseded)
        """
        base_score = 1.0

        score_reviewed = temporal_attenuation(base_score, status="reviewed")
        score_draft = temporal_attenuation(base_score, status="draft")
        score_superseded = temporal_attenuation(base_score, status="superseded")

        assert score_reviewed == pytest.approx(1.0)
        assert score_draft == pytest.approx(0.8)
        assert score_superseded == pytest.approx(0.3)
        assert calculate_temporal_attenuation(base_score, status="superseded") == pytest.approx(0.3)

    def test_temporal_attenuation_proportional_scaling(self) -> None:
        """Scores scale proportionally across arbitrary base scores."""
        base = 0.60
        assert temporal_attenuation(base, status="reviewed") == pytest.approx(0.60)
        assert temporal_attenuation(base, status="draft") == pytest.approx(0.48)
        assert temporal_attenuation(base, status="superseded") == pytest.approx(0.18)

    def test_temporal_attenuation_case_insensitive_and_fallback(self) -> None:
        """Status strings are case-insensitive and unknown statuses default gracefully."""
        assert temporal_attenuation(1.0, status="SUPERSEDED") == pytest.approx(0.3)
        assert temporal_attenuation(1.0, status="Reviewed") == pytest.approx(1.0)
        assert temporal_attenuation(1.0, status="Draft") == pytest.approx(0.8)
        # Unknown status defaults to draft (0.8)
        assert temporal_attenuation(1.0, status="experimental") == pytest.approx(0.8)
        assert temporal_attenuation(1.0, status="") == pytest.approx(0.8)

    def test_include_superseded_false_returns_zero(self) -> None:
        """When include_superseded=False, superseded notes return 0.0 while others remain active."""
        assert temporal_attenuation(0.9, status="superseded", include_superseded=False) == 0.0
        assert temporal_attenuation(
            0.9, status="reviewed", include_superseded=False
        ) == pytest.approx(0.9)
        assert temporal_attenuation(0.9, status="draft", include_superseded=False) == pytest.approx(
            0.72
        )

    def test_historical_context_removes_penalty(self) -> None:
        """When historical=True, superseded notes retrieve with multiplier 1.0 (no penalty)."""
        unpenalized = temporal_attenuation(0.75, status="superseded", historical=True)
        assert unpenalized == pytest.approx(0.75)


# =============================================================================
# 3. Retrieval Rank Adjustment Tests (70% Down-Weighting)
# =============================================================================


class TestRetrievalRankAdjustment:
    """Validate retrieval rank adjustment and down-weighting in search result candidates."""

    def test_standard_search_penalizes_superseded_notes_by_70_percent(
        self, memory_graph_store: SQLiteGraphStore
    ) -> None:
        """
        Fused retrieval scores for superseded notes are penalized by 70% (penalty factor 0.3)
        during standard searches.
        """
        candidates = [
            HybridSearchResult(
                id="c_rev",
                note_path="notes/Active.md",
                content="Architecture documentation active",
                status="reviewed",
                score=0.80,
            ),
            HybridSearchResult(
                id="c_draft",
                note_path="notes/Draft.md",
                content="Architecture documentation draft",
                status="draft",
                score=0.80,
            ),
            HybridSearchResult(
                id="c_sup",
                note_path="notes/Legacy.md",
                content="Architecture documentation legacy",
                status="superseded",
                score=0.80,
            ),
        ]

        reranked = temporal_rerank(
            candidates,
            graph_store=memory_graph_store,
            alpha=0.0,  # Pure score attenuation
        )

        res_map = {r.id: r for r in reranked}

        assert res_map["c_rev"].penalty_factor == pytest.approx(1.0)
        assert res_map["c_rev"].final_score == pytest.approx(0.80)

        assert res_map["c_draft"].penalty_factor == pytest.approx(0.8)
        assert res_map["c_draft"].final_score == pytest.approx(0.64)

        assert res_map["c_sup"].penalty_factor == pytest.approx(0.3)
        assert res_map["c_sup"].final_score == pytest.approx(0.24)  # 70% penalty

        # Rank ordering
        assert [r.id for r in reranked] == ["c_rev", "c_draft", "c_sup"]

    def test_apply_temporal_attenuation_function_standalone(self) -> None:
        """apply_temporal_attenuation standalone processes candidate list."""
        candidates = [
            HybridSearchResult(
                id="c1", note_path="A.md", content="a", status="reviewed", score=0.9
            ),
            HybridSearchResult(
                id="c2", note_path="B.md", content="b", status="superseded", score=0.9
            ),
        ]
        results = apply_temporal_attenuation(candidates)
        assert len(results) == 2
        assert results[0].id == "c1"
        assert results[0].final_score == pytest.approx(0.9)
        assert results[1].id == "c2"
        assert results[1].final_score == pytest.approx(0.27)

    def test_graph_rerank_temporal_decay_flag(self, memory_graph_store: SQLiteGraphStore) -> None:
        """graph_rerank with temporal_decay=True applies 70% down-weighting to superseded note."""
        candidate = HybridSearchResult(
            id="c_sup",
            note_path="notes/Legacy.md",
            content="Architecture legacy",
            status="superseded",
            score=0.80,
        )
        res = graph_rerank(
            [candidate], graph_store=memory_graph_store, alpha=0.0, temporal_decay=True
        )
        assert len(res) == 1
        assert res[0].penalty_factor == pytest.approx(0.3)
        assert res[0].final_score == pytest.approx(0.24)

    def test_superseded_status_inherited_from_graph_store_overrides_chunk(
        self, memory_graph_store: SQLiteGraphStore
    ) -> None:
        """If chunk reports 'draft', but SQLite note is 'superseded', 70% penalty applies."""
        memory_graph_store.sync_note_graph(
            note_path="notes/OldArch.md",
            title="Old Architecture",
            status="superseded",
            superseded_by="notes/NewArch.md",
        )

        candidate = HybridSearchResult(
            id="c_old",
            note_path="notes/OldArch.md",
            content="Old architecture text",
            status="draft",  # Stale chunk metadata
            score=0.90,
        )

        results = temporal_rerank([candidate], graph_store=memory_graph_store, alpha=0.0)
        assert len(results) == 1
        item = results[0]
        assert item.status == "superseded"
        assert item.penalty_factor == pytest.approx(0.3)
        assert item.final_score == pytest.approx(0.27)


# =============================================================================
# 4. Historical Context & Point-in-Time State Query Tests
# =============================================================================


class TestHistoricalQueries:
    """Validate temporal queries requesting historical context or point-in-time state."""

    def test_explicit_historical_query_retrieves_superseded_notes_without_penalty(
        self, memory_graph_store: SQLiteGraphStore
    ) -> None:
        """Temporal queries requesting historical context retrieve superseded notes unpenalized."""
        candidates = [
            HybridSearchResult(
                id="c_sup",
                note_path="notes/Historical.md",
                content="Historical fact",
                status="superseded",
                score=0.80,
            ),
        ]

        # 1. Standard search: penalized by 70%
        standard_res = temporal_rerank(
            candidates, graph_store=memory_graph_store, historical=False, alpha=0.0
        )
        assert standard_res[0].penalty_factor == pytest.approx(0.3)
        assert standard_res[0].final_score == pytest.approx(0.24)

        # 2. Historical query: no penalty
        historical_res = temporal_rerank(
            candidates, graph_store=memory_graph_store, historical=True, alpha=0.0
        )
        assert historical_res[0].penalty_factor == pytest.approx(1.0)
        assert historical_res[0].final_score == pytest.approx(0.80)

    def test_as_of_query_before_supersession_removes_penalty(
        self, memory_graph_store: SQLiteGraphStore
    ) -> None:
        """An as_of query set before the supersession timestamp evaluates note as active."""
        candidate = HybridSearchResult(
            id="c_temporal",
            note_path="notes/Spec.md",
            content="Protocol specification",
            status="superseded",
            score=0.90,
            metadata={
                "created": "2026-01-01T00:00:00Z",
                "superseded_at": "2026-06-01T00:00:00Z",
            },
        )

        # Query as of 2026-03-01 (when note was active and valid)
        active_res = temporal_rerank(
            [candidate],
            graph_store=memory_graph_store,
            as_of="2026-03-01T00:00:00Z",
            alpha=0.0,
        )
        assert active_res[0].penalty_factor == pytest.approx(1.0)
        assert active_res[0].final_score == pytest.approx(0.90)

        # Query as of 2026-08-01 (after it had been superseded)
        stale_res = temporal_rerank(
            [candidate],
            graph_store=memory_graph_store,
            as_of="2026-08-01T00:00:00Z",
            alpha=0.0,
        )
        assert stale_res[0].penalty_factor == pytest.approx(0.3)
        assert stale_res[0].final_score == pytest.approx(0.27)

    def test_include_superseded_false_filters_out_superseded_notes(
        self, memory_graph_store: SQLiteGraphStore
    ) -> None:
        """include_superseded=False filters out superseded notes entirely from candidate results."""
        candidates = [
            HybridSearchResult(
                id="c1", note_path="notes/A.md", content="Content", status="reviewed", score=0.8
            ),
            HybridSearchResult(
                id="c2", note_path="notes/B.md", content="Content", status="superseded", score=0.8
            ),
        ]

        filtered = temporal_rerank(
            candidates,
            graph_store=memory_graph_store,
            include_superseded=False,
            alpha=0.0,
        )
        assert len(filtered) == 1
        assert filtered[0].id == "c1"
        assert filtered[0].note_path == "notes/A.md"


# =============================================================================
# 5. End-to-End Hybrid Search Integration Tests
# =============================================================================


class TestEndToEndHybridSearchTemporalIntegration:
    """Validate full integration across hybrid retrieval pipeline with temporal engine."""

    def test_hybrid_search_temporal_decay_and_filters(
        self,
        mock_embedder: LocalEmbedder,
        temp_vector_store: LanceVectorStore,
        memory_graph_store: SQLiteGraphStore,
    ) -> None:
        """
        Verify end-to-end:
          - Standard search down-weights superseded note by 70%.
          - Historical query retrieves superseded note without penalties.
          - include_superseded=False excludes superseded note.
        """
        builder = GraphBuilder(graph_store=memory_graph_store)

        # Build notes in graph
        builder.build_note(
            note_path="notes/storage_v1.md",
            content="# Storage Engine v1\nSQLite direct storage.",
        )
        builder.build_note(
            note_path="notes/storage_v2.md",
            content=(
                "---\n"
                "title: Storage Engine v2\n"
                "status: reviewed\n"
                "supersedes: notes/storage_v1.md\n"
                "---\n"
                "# Storage Engine v2\nHybrid LanceDB vector and SQLite relational store."
            ),
        )

        # Prepare vector and BM25 chunks
        chunks = [
            MarkdownChunk(
                id="chunk_v1",
                note_path="notes/storage_v1.md",
                chunk_index=0,
                content="Storage Engine v1 SQLite direct storage tables",
                metadata={"status": "draft"},  # Stale metadata on chunk
            ),
            MarkdownChunk(
                id="chunk_v2",
                note_path="notes/storage_v2.md",
                chunk_index=0,
                content="Storage Engine v2 Hybrid LanceDB vector and SQLite relational store",
                metadata={"status": "reviewed"},
            ),
        ]
        mock_embedder.embed_chunks(chunks)
        temp_vector_store.upsert_note_chunks("notes/storage_v1.md", [chunks[0]])
        temp_vector_store.upsert_note_chunks("notes/storage_v2.md", [chunks[1]])

        bm25 = BM25Index()
        bm25.add_chunks(chunks)

        # 1. Standard search: v1 is penalized by 70% (inherited from SQLite graph store status)
        standard_results = hybrid_search(
            query="Storage Engine",
            top_k=5,
            vector_store=temp_vector_store,
            bm25_index=bm25,
            embedder=mock_embedder,
            graph_store=memory_graph_store,
        )
        assert len(standard_results) == 2
        res_by_path = {r.note_path: r for r in standard_results}
        assert standard_results[0].note_path == "notes/storage_v2.md"
        assert standard_results[1].note_path == "notes/storage_v1.md"
        assert res_by_path["notes/storage_v1.md"].status == "superseded"
        v1_penalty = getattr(res_by_path["notes/storage_v1.md"], "penalty_factor", 0.0)
        assert v1_penalty == pytest.approx(0.3)

        # 2. Historical query: v1 retrieved without 70% penalty
        historical_results = hybrid_search(
            query="Storage Engine",
            top_k=5,
            vector_store=temp_vector_store,
            bm25_index=bm25,
            embedder=mock_embedder,
            graph_store=memory_graph_store,
            historical=True,
        )
        assert len(historical_results) == 2
        hist_by_path = {r.note_path: r for r in historical_results}
        hist_v1_penalty = getattr(hist_by_path["notes/storage_v1.md"], "penalty_factor", 0.0)
        assert hist_v1_penalty == pytest.approx(1.0)

        # 3. Filter query: include_superseded=False
        filtered_results = hybrid_search(
            query="Storage Engine",
            top_k=5,
            vector_store=temp_vector_store,
            bm25_index=bm25,
            embedder=mock_embedder,
            graph_store=memory_graph_store,
            include_superseded=False,
        )
        assert len(filtered_results) == 1
        assert filtered_results[0].note_path == "notes/storage_v2.md"
