"""Unit tests for topological graph traversal, k-hop expansion, and graph-aware re-ranking."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from synapse.graph.traverse import (
    compute_neighborhood_overlap,
    compute_shared_connections,
    expand_subgraph,
    get_1hop_neighbors,
    get_2hop_neighbors,
    get_k_hop_neighbors,
)
from synapse.indexer.embedder import LocalEmbedder
from synapse.models import Subgraph
from synapse.retrieval.bm25 import BM25Index
from synapse.retrieval.hybrid import HybridSearchResult, hybrid_search
from synapse.retrieval.rerank import (
    DEFAULT_RERANK_ALPHA,
    DEFAULT_SUPERSEDED_PENALTY,
    GraphReranker,
    RerankedSearchResult,
    graph_rerank,
    rerank_by_graph,
)
from synapse.storage.graph_store import SQLiteGraphStore


class MockEmbedder(LocalEmbedder):
    """Deterministic mock embedder for hybrid search integration tests."""

    def __init__(self, dimension: int = 4) -> None:
        self.dimension = dimension

    def embed_text(self, text: str) -> list[float]:
        val = float(len(text) % 10) / 10.0
        return [val] * self.dimension

    def embed_query(self, query: str) -> list[float]:
        return self.embed_text(query)

    def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]


@pytest.fixture
def memory_graph_store() -> Iterator[SQLiteGraphStore]:
    """Provide an in-memory SQLiteGraphStore for unit tests."""
    store = SQLiteGraphStore(db_path=":memory:")
    yield store
    store.close()


@pytest.fixture
def populated_graph(memory_graph_store: SQLiteGraphStore) -> SQLiteGraphStore:
    """
    Populate a multi-cluster knowledge graph topology.

    Topology:
      - notes/A.md: links to notes/B.md, notes/C.md
      - notes/B.md: links to notes/A.md, notes/D.md
      - notes/C.md: links to notes/D.md
      - notes/D.md: links to notes/E.md
      - notes/E.md: status='superseded', links to notes/A.md (completes cycle)
      - notes/Isolated.md: no links
      - notes/Disjoint1.md <-> notes/Disjoint2.md (isolated pair)
    """
    store = memory_graph_store

    store.sync_note_graph(
        note_path="notes/A.md",
        title="Note A",
        status="reviewed",
        links=["notes/B.md", "notes/C.md"],
        tags=["core", "topology"],
    )
    store.sync_note_graph(
        note_path="notes/B.md",
        title="Note B",
        status="reviewed",
        links=["notes/A.md", "notes/D.md"],
        tags=["core"],
    )
    store.sync_note_graph(
        note_path="notes/C.md",
        title="Note C",
        status="draft",
        links=["notes/D.md"],
        tags=["branch"],
    )
    store.sync_note_graph(
        note_path="notes/D.md",
        title="Note D",
        status="draft",
        links=["notes/E.md"],
        tags=["bridge"],
    )
    store.sync_note_graph(
        note_path="notes/E.md",
        title="Note E",
        status="superseded",
        links=["notes/A.md"],  # cycle back to A
        tags=["legacy"],
    )
    store.sync_note_graph(
        note_path="notes/Isolated.md",
        title="Isolated Note",
        status="draft",
        links=[],
        tags=["lonely"],
    )
    store.sync_note_graph(
        note_path="notes/Disjoint1.md",
        title="Disjoint 1",
        status="draft",
        links=["notes/Disjoint2.md"],
    )
    store.sync_note_graph(
        note_path="notes/Disjoint2.md",
        title="Disjoint 2",
        status="draft",
        links=["notes/Disjoint1.md"],
    )

    return store


# =============================================================================
# 1. Topological Graph Traversal & Cycle Protection Tests
# =============================================================================


class TestSubgraphExpansion:
    """Test expand_subgraph behavior, directional traversal, and cycle protection."""

    def test_empty_seed_notes(self, populated_graph: SQLiteGraphStore) -> None:
        subgraph = expand_subgraph(populated_graph, seed_notes=[])
        assert isinstance(subgraph, Subgraph)
        assert len(subgraph.nodes) == 0
        assert len(subgraph.edges) == 0
        assert subgraph.node_ids == set()

    def test_single_hop_expansion(self, populated_graph: SQLiteGraphStore) -> None:
        # Note C links to D.md, and has incoming link from A.md
        subgraph = expand_subgraph(populated_graph, seed_notes=["notes/C.md"], max_depth=1)
        node_ids = subgraph.node_ids

        assert "notes/C.md" in node_ids
        assert "notes/A.md" in node_ids  # incoming backlink
        assert "notes/D.md" in node_ids  # outgoing wikilink
        assert "notes/B.md" not in node_ids  # 2 hops away

        # Verify directionality helpers
        outgoing = subgraph.get_outgoing_edges("notes/C.md")
        assert len(outgoing) == 1
        assert outgoing[0].target_id == "notes/D.md"

        incoming = subgraph.get_incoming_edges("notes/C.md")
        assert len(incoming) == 1
        assert incoming[0].source_id == "notes/A.md"

        connections = subgraph.get_connections("notes/C.md")
        assert len(connections["outgoing"]) == 1
        assert len(connections["incoming"]) == 1

    def test_multi_hop_expansion(self, populated_graph: SQLiteGraphStore) -> None:
        # Starting from A.md:
        # Depth 1: B.md, C.md (and E.md via incoming link)
        # Depth 2: D.md
        subgraph = expand_subgraph(populated_graph, seed_notes=["notes/A.md"], max_depth=2)
        node_ids = subgraph.node_ids

        assert {"notes/A.md", "notes/B.md", "notes/C.md", "notes/D.md", "notes/E.md"}.issubset(
            node_ids
        )
        assert "notes/Isolated.md" not in node_ids
        assert "notes/Disjoint1.md" not in node_ids

    def test_depth_zero_returns_seeds_only(self, populated_graph: SQLiteGraphStore) -> None:
        subgraph = expand_subgraph(populated_graph, seed_notes=["notes/A.md"], max_depth=0)
        assert subgraph.node_ids == {"notes/A.md"}

    def test_cycle_guard_infinite_loop_protection(
        self, memory_graph_store: SQLiteGraphStore
    ) -> None:
        """Verify circular links (A -> B -> C -> A) traverse without infinite loops."""
        store = memory_graph_store

        store.sync_note_graph("notes/1.md", links=["notes/2.md"])
        store.sync_note_graph("notes/2.md", links=["notes/3.md"])
        store.sync_note_graph("notes/3.md", links=["notes/1.md"])  # Cycle

        subgraph = expand_subgraph(store, seed_notes=["notes/1.md"], max_depth=10)
        assert subgraph.node_ids == {"notes/1.md", "notes/2.md", "notes/3.md"}
        assert len(subgraph.edges) == 3

    def test_self_referencing_loop(self, memory_graph_store: SQLiteGraphStore) -> None:
        """Verify note linking to itself does not cause traversal loops."""
        store = memory_graph_store
        store.sync_note_graph("notes/self.md", links=["notes/self.md"])

        subgraph = expand_subgraph(store, seed_notes=["notes/self.md"], max_depth=5)
        assert subgraph.node_ids == {"notes/self.md"}

    def test_complex_cyclic_mesh(self, memory_graph_store: SQLiteGraphStore) -> None:
        """Dense cyclic mesh with bidirectional links across 5 nodes."""
        store = memory_graph_store
        nodes = [f"notes/node_{i}.md" for i in range(5)]
        for i, n in enumerate(nodes):
            next_node = nodes[(i + 1) % 5]
            prev_node = nodes[(i - 1) % 5]
            store.sync_note_graph(n, links=[next_node, prev_node])

        subgraph = expand_subgraph(store, seed_notes=["notes/node_0.md"], max_depth=4)
        assert subgraph.node_ids == set(nodes)

    def test_directional_expansion_outgoing_only(self, populated_graph: SQLiteGraphStore) -> None:
        # notes/C.md outgoing link points to notes/D.md only
        subgraph = expand_subgraph(
            populated_graph,
            seed_notes=["notes/C.md"],
            max_depth=1,
            direction="outgoing",
        )
        assert subgraph.node_ids == {"notes/C.md", "notes/D.md"}
        assert "notes/A.md" not in subgraph.node_ids

    def test_directional_expansion_incoming_only(self, populated_graph: SQLiteGraphStore) -> None:
        # notes/C.md incoming backlink comes from notes/A.md only
        subgraph = expand_subgraph(
            populated_graph,
            seed_notes=["notes/C.md"],
            max_depth=1,
            direction="incoming",
        )
        assert subgraph.node_ids == {"notes/C.md", "notes/A.md"}
        assert "notes/D.md" not in subgraph.node_ids

    def test_unresolved_links_inclusion(self, memory_graph_store: SQLiteGraphStore) -> None:
        store = memory_graph_store
        store.sync_note_graph("notes/existing.md", links=["notes/unwritten_future.md"])

        # With include_unresolved=False (default)
        subgraph_clean = expand_subgraph(store, seed_notes=["notes/existing.md"], max_depth=1)
        assert "notes/existing.md" in subgraph_clean.node_ids
        assert "notes/unwritten_future.md" not in [
            n.id for n in subgraph_clean.nodes if n.node_type == "note"
        ]

        # With include_unresolved=True
        subgraph_stub = expand_subgraph(
            store,
            seed_notes=["notes/existing.md"],
            max_depth=1,
            include_unresolved=True,
        )
        assert "notes/unwritten_future.md" in subgraph_stub.node_ids
        unresolved_node = subgraph_stub.get_node("notes/unwritten_future.md")
        assert unresolved_node is not None
        assert unresolved_node.node_type == "unresolved"

    def test_multiple_seed_notes(self, populated_graph: SQLiteGraphStore) -> None:
        subgraph = expand_subgraph(
            populated_graph,
            seed_notes=["notes/A.md", "notes/Disjoint1.md"],
            max_depth=1,
        )
        node_ids = subgraph.node_ids
        assert "notes/A.md" in node_ids
        assert "notes/B.md" in node_ids
        assert "notes/Disjoint1.md" in node_ids
        assert "notes/Disjoint2.md" in node_ids
        assert "notes/Isolated.md" not in node_ids

    def test_subgraph_helpers(self, populated_graph: SQLiteGraphStore) -> None:
        subgraph = expand_subgraph(populated_graph, seed_notes=["notes/A.md"], max_depth=1)
        node_a = subgraph.get_node("notes/A.md")
        assert node_a is not None
        assert node_a.title == "Note A"

        assert subgraph.get_node("non_existent") is None

        neighbors = subgraph.get_neighbors("notes/A.md", direction="outgoing")
        neighbor_ids = {n.id for n in neighbors}
        assert neighbor_ids == {"notes/B.md", "notes/C.md"}

        adj_ids = subgraph.get_adjacent_node_ids("notes/A.md", direction="incoming")
        assert "notes/B.md" in adj_ids or "notes/E.md" in adj_ids


# =============================================================================
# 2. Structural Graph Utility Functions Tests
# =============================================================================


class TestGraphUtilities:
    """Test k-hop neighbor lookup and structural overlap computation."""

    def test_get_1hop_neighbors(self, populated_graph: SQLiteGraphStore) -> None:
        neighbors = get_1hop_neighbors(populated_graph, "notes/A.md")
        # Outgoing: B, C. Incoming: B, E.
        assert neighbors == {"notes/B.md", "notes/C.md", "notes/E.md"}

    def test_get_2hop_neighbors_inclusive_and_exclusive(
        self, populated_graph: SQLiteGraphStore
    ) -> None:
        # Inclusive of 1-hop
        all_within_2 = get_2hop_neighbors(populated_graph, "notes/A.md", include_1hop=True)
        assert {"notes/B.md", "notes/C.md", "notes/D.md", "notes/E.md"}.issubset(all_within_2)

        # Strictly 2-hop (excluding 1-hop: B, C, E)
        strict_2hop = get_2hop_neighbors(populated_graph, "notes/A.md", include_1hop=False)
        assert strict_2hop == {"notes/D.md"}

    def test_compute_neighborhood_overlap(self) -> None:
        set1 = {"notes/1.md", "notes/2.md", "notes/3.md"}
        set2 = {"notes/2.md", "notes/3.md", "notes/4.md"}
        # Intersection = 2, Union = 4 -> Jaccard = 0.5
        assert compute_neighborhood_overlap(set1, set2) == pytest.approx(0.5)

        # Disjoint sets
        assert compute_neighborhood_overlap({"notes/1.md"}, {"notes/2.md"}) == 0.0

        # Empty sets
        assert compute_neighborhood_overlap(set(), set1) == 0.0

    def test_compute_shared_connections(self, populated_graph: SQLiteGraphStore) -> None:
        candidates = ["notes/A.md", "notes/B.md", "notes/D.md", "notes/Isolated.md"]
        metrics = compute_shared_connections(populated_graph, candidate_notes=candidates)

        assert "notes/A.md" in metrics
        assert "notes/Isolated.md" in metrics

        # Note A is directly connected to B
        assert "notes/B.md" in metrics["notes/A.md"]["direct_connections"]
        # Note A is reachable in 2-hops to D
        assert "notes/D.md" in metrics["notes/A.md"]["indirect_connections"]
        # Isolated note has 0 connections
        assert metrics["notes/Isolated.md"]["co_occurrence_count"] == 0


# =============================================================================
# 3. Graph-Aware Re-Ranking Tests
# =============================================================================


class TestGraphRerank:
    """Test graph centrality re-ranking, candidate scoring, and superseded penalty."""

    def test_empty_candidates_returns_empty_list(self, populated_graph: SQLiteGraphStore) -> None:
        res = graph_rerank([], graph_store=populated_graph)
        assert res == []

    def test_candidates_without_graph_store(self) -> None:
        candidates = [
            HybridSearchResult(
                id="chunk_1",
                note_path="notes/A.md",
                content="Sample A",
                score=0.8,
            ),
            HybridSearchResult(
                id="chunk_2",
                note_path="notes/B.md",
                content="Sample B",
                score=0.6,
            ),
        ]
        # With graph_store=None, graph_score is 0.0
        res = graph_rerank(candidates, graph_store=None, alpha=0.25)
        assert len(res) == 2
        assert res[0].id == "chunk_1"
        assert res[0].graph_score == 0.0
        # Final score = (1 - 0.25) * 0.8 + 0.25 * 0.0 = 0.6
        assert res[0].final_score == pytest.approx(0.60)
        assert res[0].score == res[0].final_score
        assert res[0].penalty_factor == 1.0

    def test_connected_to_multiple_top_hits_elevated(
        self, populated_graph: SQLiteGraphStore
    ) -> None:
        """
        Notes connected to multiple top hits receive higher final scores than isolated
        notes with identical text similarity.
        """
        # Create candidates with IDENTICAL fused RRF score (0.70)
        candidates = [
            HybridSearchResult(
                id="c_isolated",
                note_path="notes/Isolated.md",
                content="Isolated content",
                score=0.70,
            ),
            HybridSearchResult(
                id="c_A",
                note_path="notes/A.md",
                content="Core A content",
                score=0.70,
            ),
            HybridSearchResult(
                id="c_B",
                note_path="notes/B.md",
                content="Core B content",
                score=0.70,
            ),
            HybridSearchResult(
                id="c_C",
                note_path="notes/C.md",
                content="Core C content",
                score=0.70,
            ),
        ]

        reranked = graph_rerank(
            candidates,
            graph_store=populated_graph,
            alpha=0.25,
            top_n=4,
        )

        scores_by_path = {r.note_path: r for r in reranked}

        # Note A connects to B and C in top hits -> multiple connections
        # Note Isolated connects to nothing -> 0 connections
        assert scores_by_path["notes/A.md"].graph_score > 0.0
        assert scores_by_path["notes/Isolated.md"].graph_score == 0.0

        # Note A final score must be strictly higher than Isolated note
        assert (
            scores_by_path["notes/A.md"].final_score
            > scores_by_path["notes/Isolated.md"].final_score
        )

        # Isolated note must drop to the bottom of the ranking
        assert reranked[-1].note_path == "notes/Isolated.md"
        assert reranked[0].note_path in ("notes/A.md", "notes/B.md")

    def test_superseded_status_down_weighted_by_50_percent(
        self, populated_graph: SQLiteGraphStore
    ) -> None:
        """Notes with status 'superseded' receive a 50% score penalty (penalty factor = 0.5)."""
        candidates = [
            HybridSearchResult(
                id="c_active",
                note_path="notes/B.md",
                content="Active note",
                status="reviewed",
                score=0.80,
            ),
            HybridSearchResult(
                id="c_superseded",
                note_path="notes/E.md",
                content="Superseded note",
                status="superseded",
                score=0.80,
            ),
        ]

        reranked = graph_rerank(
            candidates,
            graph_store=populated_graph,
            alpha=0.25,
            superseded_penalty=0.5,
        )

        results_by_path = {r.note_path: r for r in reranked}
        sup_result = results_by_path["notes/E.md"]
        act_result = results_by_path["notes/B.md"]

        assert sup_result.penalty_factor == 0.5
        assert act_result.penalty_factor == 1.0

        # The combined unpenalized score for E
        unpenalized = (1.0 - 0.25) * sup_result.rrf_score + 0.25 * sup_result.graph_score
        assert sup_result.final_score == pytest.approx(unpenalized * 0.5)

        # Superseded note is ranked lower despite identical starting RRF score
        assert act_result.final_score > sup_result.final_score
        assert reranked[0].note_path == "notes/B.md"
        assert reranked[1].note_path == "notes/E.md"

    def test_superseded_status_inherited_from_graph_store(
        self, populated_graph: SQLiteGraphStore
    ) -> None:
        """If chunk status is 'draft', but note in SQLite is 'superseded', penalty applies."""

        candidate = HybridSearchResult(
            id="c_e",
            note_path="notes/E.md",
            content="Superseded note without status on chunk",
            status="draft",  # Chunk says draft
            score=0.80,
        )

        reranked = graph_rerank([candidate], graph_store=populated_graph)
        assert len(reranked) == 1
        assert reranked[0].status == "superseded"
        assert reranked[0].penalty_factor == 0.5

    def test_custom_alpha_weights(self, populated_graph: SQLiteGraphStore) -> None:
        candidates = [
            HybridSearchResult(
                id="c_isolated",
                note_path="notes/Isolated.md",
                content="Isolated note",
                score=0.90,  # High lexical score
            ),
            HybridSearchResult(
                id="c_connected",
                note_path="notes/A.md",
                content="Connected note",
                score=0.20,  # Low lexical score
            ),
            HybridSearchResult(
                id="c_other",
                note_path="notes/B.md",
                content="Other connected note",
                score=0.50,
            ),
        ]

        # 1. Alpha = 0.0 (Pure RRF, graph has zero influence)
        res_alpha_0 = graph_rerank(candidates, graph_store=populated_graph, alpha=0.0)
        assert res_alpha_0[0].note_path == "notes/Isolated.md"
        assert res_alpha_0[0].final_score == pytest.approx(0.90)

        # 2. Alpha = 1.0 (Pure graph centrality)
        res_alpha_1 = graph_rerank(candidates, graph_store=populated_graph, alpha=1.0)
        # Note A connects to B; Note Isolated connects to 0
        assert res_alpha_1[0].note_path in ("notes/A.md", "notes/B.md")
        assert res_alpha_1[-1].note_path == "notes/Isolated.md"
        assert res_alpha_1[-1].final_score == pytest.approx(0.0)

    def test_custom_top_n_and_top_k(self, populated_graph: SQLiteGraphStore) -> None:
        candidates = [
            HybridSearchResult(
                id=f"c_{i}", note_path=f"notes/doc_{i}.md", content="text", score=1.0 / (i + 1)
            )
            for i in range(10)
        ]

        # Truncate output to top_k = 3
        res = graph_rerank(candidates, graph_store=populated_graph, top_k=3)
        assert len(res) == 3

    def test_disjoint_subgraphs_rerank(self, populated_graph: SQLiteGraphStore) -> None:
        """Notes in disjoint clusters evaluate connectivity within their respective components."""
        candidates = [
            HybridSearchResult(id="c1", note_path="notes/Disjoint1.md", content="D1", score=0.6),
            HybridSearchResult(id="c2", note_path="notes/Disjoint2.md", content="D2", score=0.6),
            HybridSearchResult(id="c3", note_path="notes/Isolated.md", content="Iso", score=0.6),
        ]
        res = graph_rerank(candidates, graph_store=populated_graph, alpha=0.25)
        # Disjoint1 and Disjoint2 link to each other -> graph score > 0
        # Isolated links to nothing -> graph score = 0
        res_map = {r.note_path: r for r in res}
        assert res_map["notes/Disjoint1.md"].graph_score > 0.0
        assert res_map["notes/Disjoint2.md"].graph_score > 0.0
        assert res_map["notes/Isolated.md"].graph_score == 0.0
        assert res[-1].note_path == "notes/Isolated.md"

    def test_graph_reranker_class_interface(self, populated_graph: SQLiteGraphStore) -> None:
        reranker = GraphReranker(
            graph_store=populated_graph,
            alpha=0.30,
            top_n=10,
            superseded_penalty=0.5,
        )
        candidates = [
            HybridSearchResult(id="c_a", note_path="notes/A.md", content="Content A", score=0.7),
            HybridSearchResult(id="c_b", note_path="notes/B.md", content="Content B", score=0.7),
        ]
        res = reranker.rerank(candidates)
        assert len(res) == 2
        assert isinstance(res[0], RerankedSearchResult)
        assert res[0].final_score > 0.0

    def test_score_breakdowns_integrity(self, populated_graph: SQLiteGraphStore) -> None:
        candidate = HybridSearchResult(
            id="c_b",
            note_path="notes/B.md",
            content="Content B",
            score=0.60,
        )
        res = graph_rerank([candidate], graph_store=populated_graph)
        item = res[0]
        assert hasattr(item, "rrf_score")
        assert hasattr(item, "graph_score")
        assert hasattr(item, "penalty_factor")
        assert hasattr(item, "final_score")
        assert item.score == item.final_score


# =============================================================================
# 4. End-to-End Hybrid Search with Graph Rerank Integration
# =============================================================================


class TestHybridSearchGraphIntegration:
    """Test full integration between vector store, BM25, and graph re-ranking."""

    def test_hybrid_search_with_graph_reranking(self, tmp_path: Path) -> None:
        db_path = tmp_path / "graph.db"
        graph_store = SQLiteGraphStore(db_path=db_path)

        graph_store.sync_note_graph("guide.md", title="Guide", links=["api.md"])
        graph_store.sync_note_graph("api.md", title="API", links=["guide.md"])
        graph_store.sync_note_graph("faq.md", title="FAQ", links=[])

        # Prepare BM25 index with chunks
        bm25 = BM25Index()
        bm25.add_chunk(
            {
                "id": "chunk_guide",
                "note_path": "guide.md",
                "content": "authentication and security guide",
                "header_path": "Guide > Auth",
                "metadata": {"status": "reviewed"},
            }
        )
        bm25.add_chunk(
            {
                "id": "chunk_api",
                "note_path": "api.md",
                "content": "security api reference endpoints",
                "header_path": "API > Endpoints",
                "metadata": {"status": "reviewed"},
            }
        )
        bm25.add_chunk(
            {
                "id": "chunk_faq",
                "note_path": "faq.md",
                "content": "general security questions",
                "header_path": "FAQ",
                "metadata": {"status": "draft"},
            }
        )

        # Search with BM25 only + graph store
        results = hybrid_search(
            query="security",
            top_k=5,
            bm25_index=bm25,
            vector_store=None,
            graph_store=graph_store,
            rerank_alpha=0.3,
        )

        assert len(results) == 3
        # Results should be instances of RerankedSearchResult
        assert isinstance(results[0], RerankedSearchResult)

        # Both guide.md and api.md link to each other, so they should be elevated
        # above isolated faq.md
        paths = [r.note_path for r in results]
        assert "guide.md" in paths[:2]
        assert "api.md" in paths[:2]
        assert results[-1].note_path == "faq.md"

        graph_store.close()

    def test_aliases_and_constants(self, populated_graph: SQLiteGraphStore) -> None:
        assert rerank_by_graph is graph_rerank
        assert DEFAULT_RERANK_ALPHA == 0.25
        assert DEFAULT_SUPERSEDED_PENALTY == 0.5
        assert get_k_hop_neighbors(populated_graph, "notes/A.md", k=1) == (
            get_1hop_neighbors(populated_graph, "notes/A.md")
        )
