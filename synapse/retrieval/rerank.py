"""Graph-aware re-ranking combining RRF scores, structural centrality, and temporal decay."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from synapse.graph.traverse import get_1hop_neighbors, get_2hop_neighbors
from synapse.retrieval.hybrid import HybridSearchResult
from synapse.storage.graph_store import SQLiteGraphStore, _normalize_path

logger = logging.getLogger(__name__)

DEFAULT_RERANK_ALPHA = 0.25
DEFAULT_SUPERSEDED_PENALTY = 0.5
DEFAULT_TOP_N = 20


class RerankedSearchResult(HybridSearchResult):
    """
    Graph-aware re-ranked candidate result combining RRF score, structural centrality,
    and penalties.


    Contains full intermediate ranking details, score breakdowns (RRF score, graph score,
    penalty factor, final score), and connected top-hit paths.
    """

    rrf_score: float = 0.0
    graph_score: float = 0.0
    penalty_factor: float = 1.0
    final_score: float = 0.0
    connected_hits: list[str] = Field(default_factory=list)


def _extract_candidate_data(candidate: Any) -> dict[str, Any]:
    """Extract standard attribute dictionary from a HybridSearchResult, dict, or object."""
    if isinstance(candidate, HybridSearchResult):
        return {
            "id": candidate.id,
            "note_path": _normalize_path(candidate.note_path),
            "content": candidate.content,
            "header_path": candidate.header_path,
            "vector_rank": candidate.vector_rank,
            "bm25_rank": candidate.bm25_rank,
            "vector_score": candidate.vector_score,
            "vector_distance": candidate.vector_distance,
            "bm25_score": candidate.bm25_score,
            "rrf_score": float(candidate.score),
            "tags": list(candidate.tags),
            "status": str(candidate.status),
            "metadata": dict(candidate.metadata),
        }
    if isinstance(candidate, dict):
        note_p = str(candidate.get("note_path", candidate.get("path", "")))
        score_val = candidate.get("score", candidate.get("rrf_score", 0.0))
        return {
            "id": str(candidate.get("id", note_p)),
            "note_path": _normalize_path(note_p),
            "content": str(candidate.get("content", "")),
            "header_path": candidate.get("header_path"),
            "vector_rank": candidate.get("vector_rank"),
            "bm25_rank": candidate.get("bm25_rank"),
            "vector_score": candidate.get("vector_score"),
            "vector_distance": candidate.get("vector_distance"),
            "bm25_score": candidate.get("bm25_score"),
            "rrf_score": float(score_val) if score_val is not None else 0.0,
            "tags": list(candidate.get("tags", [])),
            "status": str(candidate.get("status", "draft")),
            "metadata": dict(candidate.get("metadata", {})),
        }

    # Fallback attribute access
    note_p = str(getattr(candidate, "note_path", getattr(candidate, "path", "")))
    score_val = getattr(candidate, "score", getattr(candidate, "rrf_score", 0.0))
    return {
        "id": str(getattr(candidate, "id", note_p)),
        "note_path": _normalize_path(note_p),
        "content": str(getattr(candidate, "content", "")),
        "header_path": getattr(candidate, "header_path", None),
        "vector_rank": getattr(candidate, "vector_rank", None),
        "bm25_rank": getattr(candidate, "bm25_rank", None),
        "vector_score": getattr(candidate, "vector_score", None),
        "vector_distance": getattr(candidate, "vector_distance", None),
        "bm25_score": getattr(candidate, "bm25_score", None),
        "rrf_score": float(score_val) if score_val is not None else 0.0,
        "tags": list(getattr(candidate, "tags", [])),
        "status": str(getattr(candidate, "status", "draft")),
        "metadata": dict(getattr(candidate, "metadata", {})),
    }


def graph_rerank(
    candidates: Sequence[HybridSearchResult | dict[str, Any] | Any],
    graph_store: SQLiteGraphStore | None = None,
    alpha: float = DEFAULT_RERANK_ALPHA,
    top_n: int = DEFAULT_TOP_N,
    top_k: int | None = None,
    superseded_penalty: float = DEFAULT_SUPERSEDED_PENALTY,
) -> list[RerankedSearchResult]:
    """
    Re-rank hybrid retrieval candidates using wikilink graph topology and status decay.

    Computes structural centrality across top-N hits by evaluating 1-hop and 2-hop
    neighborhood connections and shared overlap. Combines the fused RRF similarity
    with the graph co-occurrence score:

        Combined_Score(d) = (1 - alpha) * RRF_Score(d) + alpha * Graph_Score(d)

    If a candidate note has status 'superseded', applies a penalty multiplier (default 0.5):

        Final_Score(d) = Combined_Score(d) * (0.5 if superseded else 1.0)

    Args:
        candidates: Candidate search results (e.g. from reciprocal_rank_fusion or hybrid_search).
        graph_store: SQLiteGraphStore instance for topological neighbor inspection.
        alpha: Weight of the graph score in [0.0, 1.0] (default 0.25).
        top_n: Number of leading candidates to form the structural reference hit set (default 20).
        top_k: Optional maximum number of re-ranked candidates to return.
        superseded_penalty: Penalty multiplier for superseded notes (default 0.5).

    Returns:
        List of RerankedSearchResult instances sorted descending by final score.
    """
    if not candidates:
        return []

    effective_alpha = min(1.0, max(0.0, float(alpha)))
    penalty_mult = min(1.0, max(0.0, float(superseded_penalty)))

    # Parse and normalize candidate records
    parsed_candidates = [_extract_candidate_data(c) for c in candidates]

    # Select top-N reference candidate pool for structural co-occurrence
    n_limit = max(1, top_n)
    top_n_subset = parsed_candidates[:n_limit]
    top_n_notes: list[str] = []
    seen_top_notes: set[str] = set()
    for c in top_n_subset:
        np = c["note_path"]
        if np and np not in seen_top_notes:
            seen_top_notes.add(np)
            top_n_notes.append(np)

    # Compute graph neighborhood connections if graph_store is supplied
    graph_scores: dict[str, float] = {}
    connected_map: dict[str, list[str]] = {}

    all_note_paths = list(
        dict.fromkeys([c["note_path"] for c in parsed_candidates if c["note_path"]])
    )

    if graph_store is not None and len(top_n_notes) > 1:
        # Precompute 1-hop and 2-hop neighborhoods for relevant notes
        n1_map: dict[str, set[str]] = {}
        n2_strict_map: dict[str, set[str]] = {}

        notes_to_fetch = list(set(top_n_notes) | set(all_note_paths))
        for np in notes_to_fetch:
            n1_map[np] = get_1hop_neighbors(graph_store, np, direction="both")
            n2_strict_map[np] = get_2hop_neighbors(
                graph_store, np, direction="both", include_1hop=False
            )

        for np in all_note_paths:
            other_top_notes = [o for o in top_n_notes if o != np]
            total_possible = len(other_top_notes)

            if total_possible == 0:
                graph_scores[np] = 0.0
                connected_map[np] = []
                continue

            connected_other_hits: list[str] = []
            connection_points = 0.0

            for o in other_top_notes:
                is_direct = o in n1_map.get(np, set())
                common = n1_map.get(np, set()) & n1_map.get(o, set())
                is_2hop = o in n2_strict_map.get(np, set())

                if is_direct:
                    connected_other_hits.append(o)
                    connection_points += 1.0
                elif common or is_2hop:
                    connected_other_hits.append(o)
                    if common:
                        union_len = len(n1_map.get(np, set()) | n1_map.get(o, set()))
                        jaccard = len(common) / union_len if union_len > 0 else 0.0
                        # Shared intermediate bridge bonus between 0.5 and 0.75
                        connection_points += 0.5 + 0.25 * jaccard
                    else:
                        connection_points += 0.4

            raw_graph_score = connection_points / float(total_possible)
            graph_scores[np] = min(1.0, max(0.0, raw_graph_score))
            connected_map[np] = sorted(connected_other_hits)
    else:
        for np in all_note_paths:
            graph_scores[np] = 0.0
            connected_map[np] = []

    # Combine RRF scores, graph scores, and penalties
    results: list[RerankedSearchResult] = []
    for c in parsed_candidates:
        np = c["note_path"]
        rrf_s = c["rrf_score"]
        graph_s = graph_scores.get(np, 0.0)

        # Linear combination
        combined = (1.0 - effective_alpha) * rrf_s + effective_alpha * graph_s

        # Lifecycle status resolution: candidate status takes priority, fallback to graph store
        status_str = str(c.get("status", "draft")).strip().lower()
        if graph_store is not None and status_str != "superseded" and np:
            node = graph_store.get_node(np)
            if node and str(node.status).strip().lower() == "superseded":
                status_str = "superseded"

        if status_str == "superseded":
            penalty_factor = penalty_mult
        else:
            penalty_factor = 1.0

        final_s = combined * penalty_factor

        result_item = RerankedSearchResult(
            id=c["id"],
            note_path=c["note_path"],
            content=c["content"],
            header_path=c["header_path"],
            vector_rank=c["vector_rank"],
            bm25_rank=c["bm25_rank"],
            vector_score=c["vector_score"],
            vector_distance=c["vector_distance"],
            bm25_score=c["bm25_score"],
            rrf_score=rrf_s,
            graph_score=graph_s,
            penalty_factor=penalty_factor,
            final_score=final_s,
            score=final_s,
            tags=c["tags"],
            status=status_str,
            metadata=c["metadata"],
            connected_hits=connected_map.get(np, []),
        )
        results.append(result_item)

    # Sort descending by final_score, breaking ties with rrf_score and chunk id
    results.sort(key=lambda r: (-r.final_score, -r.rrf_score, r.id))

    if top_k is not None and top_k > 0:
        return results[:top_k]
    return results


# Canonical alias
rerank_by_graph = graph_rerank


class GraphReranker:
    """
    Configurable re-ranking engine combining RRF similarity and graph centrality.

    Provides a stateful interface around `graph_rerank` for dependency injection.
    """

    def __init__(
        self,
        graph_store: SQLiteGraphStore | None = None,
        alpha: float = DEFAULT_RERANK_ALPHA,
        top_n: int = DEFAULT_TOP_N,
        superseded_penalty: float = DEFAULT_SUPERSEDED_PENALTY,
    ) -> None:
        self.graph_store = graph_store
        self.alpha = alpha
        self.top_n = top_n
        self.superseded_penalty = superseded_penalty

    def rerank(
        self,
        candidates: Sequence[HybridSearchResult | dict[str, Any] | Any],
        top_k: int | None = None,
        alpha: float | None = None,
        top_n: int | None = None,
        superseded_penalty: float | None = None,
    ) -> list[RerankedSearchResult]:
        """Execute graph-aware re-ranking over candidate results."""
        return graph_rerank(
            candidates=candidates,
            graph_store=self.graph_store,
            alpha=self.alpha if alpha is None else alpha,
            top_n=self.top_n if top_n is None else top_n,
            top_k=top_k,
            superseded_penalty=(
                self.superseded_penalty if superseded_penalty is None else superseded_penalty
            ),
        )
