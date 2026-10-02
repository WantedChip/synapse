"""Graph-aware re-ranking combining RRF scores, structural centrality, and temporal decay."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic import Field

from synapse.graph.traverse import get_1hop_neighbors, get_2hop_neighbors
from synapse.retrieval.hybrid import HybridSearchResult
from synapse.storage.graph_store import SQLiteGraphStore, _normalize_path

logger = logging.getLogger(__name__)

DEFAULT_RERANK_ALPHA = 0.25
DEFAULT_SUPERSEDED_PENALTY = 0.5
DEFAULT_TEMPORAL_SUPERSEDED_PENALTY = 0.3
DEFAULT_TOP_N = 20

TEMPORAL_STATUS_WEIGHTS: dict[str, float] = {
    "reviewed": 1.0,
    "draft": 0.8,
    "superseded": 0.3,
}


def _parse_timestamp(val: datetime | str | float | int | None) -> datetime | None:
    """Normalize input datetime, ISO string, or timestamp into UTC datetime."""
    if val is None:
        return None
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=UTC)
        return val
    if isinstance(val, (int, float)):
        return datetime.fromtimestamp(float(val), tz=UTC)
    if isinstance(val, str):
        val_str = val.strip()
        if not val_str:
            return None
        try:
            dt = datetime.fromisoformat(val_str.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                return dt.replace(tzinfo=UTC)
            return dt
        except ValueError:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(val_str, fmt)
                return dt.replace(tzinfo=UTC)
            except ValueError:
                pass
    return None


def get_temporal_multiplier(
    status: str = "draft",
    *,
    include_superseded: bool = True,
    as_of: datetime | str | float | None = None,
    created_at: datetime | str | float | None = None,
    superseded_at: datetime | str | float | None = None,
    historical: bool = False,
    custom_weights: dict[str, float] | None = None,
) -> float:
    """
    Compute attenuation multiplier according to lifecycle status and temporal query context.

    Formula:
        Multiplier = 1.0 (if reviewed) | 0.8 (if draft) | 0.3 (if superseded)

    If historical=True, superseded notes receive multiplier 1.0 (no penalty).
    If as_of is specified and note was active as of that timestamp, no supersession penalty applies.
    If include_superseded=False and note is superseded, returns 0.0.
    """
    weights = custom_weights or TEMPORAL_STATUS_WEIGHTS
    status_clean = str(status).strip().lower() if status else "draft"

    as_of_dt = _parse_timestamp(as_of)
    created_dt = _parse_timestamp(created_at)
    superseded_dt = _parse_timestamp(superseded_at)

    # 1. Explicit historical context requested
    if historical:
        if status_clean == "superseded":
            return 1.0
        return weights.get(status_clean, weights.get("draft", 0.8))

    # 2. Point-in-time query (as_of)
    if as_of_dt is not None:
        if created_dt is not None and created_dt > as_of_dt:
            # Note created after as_of did not exist yet
            return 0.0

        if status_clean == "superseded":
            if superseded_dt is not None:
                if as_of_dt < superseded_dt:
                    # Note was still active as of as_of date -> no penalty
                    return 1.0
                return weights.get("superseded", 0.3) if include_superseded else 0.0
            # If no superseded_at known, historical query retrieves it without penalty
            return 1.0
        return weights.get(status_clean, weights.get("draft", 0.8))

    # 3. Standard search
    if status_clean == "superseded":
        if not include_superseded:
            return 0.0
        return weights.get("superseded", 0.3)

    return weights.get(status_clean, weights.get("draft", 0.8))


def temporal_attenuation(
    score: float,
    status: str = "draft",
    *,
    include_superseded: bool = True,
    as_of: datetime | str | float | None = None,
    created_at: datetime | str | float | None = None,
    superseded_at: datetime | str | float | None = None,
    historical: bool = False,
    custom_weights: dict[str, float] | None = None,
) -> float:
    """
    Calculate adjusted retrieval score using temporal attenuation function.

    Formula:
        Score_adj = Score_base * [1.0 (reviewed) | 0.8 (draft) | 0.3 (superseded)]
    """
    factor = get_temporal_multiplier(
        status=status,
        include_superseded=include_superseded,
        as_of=as_of,
        created_at=created_at,
        superseded_at=superseded_at,
        historical=historical,
        custom_weights=custom_weights,
    )
    return score * factor


# Canonical aliases
calculate_temporal_attenuation = temporal_attenuation
apply_temporal_attenuation_score = temporal_attenuation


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
    superseded_penalty: float | None = None,
    include_superseded: bool = True,
    as_of: datetime | str | float | None = None,
    historical: bool = False,
    temporal_decay: bool = False,
) -> list[RerankedSearchResult]:
    """
    Re-rank hybrid retrieval candidates using wikilink graph topology and status decay.

    Computes structural centrality across top-N hits by evaluating 1-hop and 2-hop
    neighborhood connections and shared overlap. Combines the fused RRF similarity
    with the graph co-occurrence score:

        Combined_Score(d) = (1 - alpha) * RRF_Score(d) + alpha * Graph_Score(d)

    Applies status attenuation and temporal query filters (include_superseded, as_of, historical).

    Args:
        candidates: Candidate search results (e.g. from reciprocal_rank_fusion or hybrid_search).
        graph_store: SQLiteGraphStore instance for topological neighbor inspection.
        alpha: Weight of the graph score in [0.0, 1.0] (default 0.25).
        top_n: Number of leading candidates to form the structural reference hit set (default 20).
        top_k: Optional maximum number of re-ranked candidates to return.
        superseded_penalty: Optional penalty multiplier for superseded notes
            (default 0.3 for temporal, 0.5 legacy).
        include_superseded: Whether to include superseded notes (default True).
        as_of: Optional point-in-time timestamp for historical queries.
        historical: If True, retrieves historical context without supersession penalty.
        temporal_decay: Whether to apply temporal fact attenuation
            (reviewed 1.0, draft 0.8, superseded 0.3).

    Returns:
        List of RerankedSearchResult instances sorted descending by final score.
    """
    if not candidates:
        return []

    effective_alpha = min(1.0, max(0.0, float(alpha)))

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

    # Combine RRF scores, graph scores, and status/temporal penalties
    results: list[RerankedSearchResult] = []
    is_temporal = (
        temporal_decay
        or historical
        or as_of is not None
        or not include_superseded
        or (superseded_penalty is not None and superseded_penalty != DEFAULT_SUPERSEDED_PENALTY)
    )

    for c in parsed_candidates:
        np = c["note_path"]
        rrf_s = c["rrf_score"]
        graph_s = graph_scores.get(np, 0.0)

        # Linear combination
        combined = (1.0 - effective_alpha) * rrf_s + effective_alpha * graph_s

        # Lifecycle status resolution: candidate status takes priority, fallback to graph store
        status_str = str(c.get("status", "draft")).strip().lower()
        node = None
        if graph_store is not None and np:
            node = graph_store.get_node(np)
            if node:
                if str(node.status).strip().lower() == "superseded":
                    status_str = "superseded"
                elif status_str == "draft" and str(node.status).strip().lower() == "reviewed":
                    status_str = "reviewed"

        if is_temporal:
            created_val = c.get("metadata", {}).get("created")
            superseded_val = c.get("metadata", {}).get("superseded_at")
            if node:
                if created_val is None:
                    created_val = node.frontmatter.get("created") or node.mtime
                if superseded_val is None:
                    superseded_val = node.frontmatter.get("superseded_at")

            eff_sup_penalty = (
                superseded_penalty
                if superseded_penalty is not None
                else DEFAULT_TEMPORAL_SUPERSEDED_PENALTY
            )
            weights = {
                "reviewed": 1.0,
                "draft": 0.8,
                "superseded": eff_sup_penalty,
            }

            penalty_factor = get_temporal_multiplier(
                status=status_str,
                include_superseded=include_superseded,
                as_of=as_of,
                created_at=created_val,
                superseded_at=superseded_val,
                historical=historical,
                custom_weights=weights,
            )

            # Filter out superseded items completely when requested
            if penalty_factor == 0.0 and not include_superseded and status_str == "superseded":
                continue
        else:
            eff_penalty = (
                DEFAULT_SUPERSEDED_PENALTY if superseded_penalty is None else superseded_penalty
            )
            if status_str == "superseded":
                penalty_factor = eff_penalty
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


def apply_temporal_attenuation(
    candidates: Sequence[HybridSearchResult | RerankedSearchResult | dict[str, Any] | Any],
    graph_store: SQLiteGraphStore | None = None,
    *,
    include_superseded: bool = True,
    as_of: datetime | str | float | None = None,
    historical: bool = False,
    superseded_penalty: float = DEFAULT_TEMPORAL_SUPERSEDED_PENALTY,
    top_k: int | None = None,
) -> list[RerankedSearchResult]:
    """
    Apply temporal attenuation across candidate search results.

    Formula:
        Score_adj = Score_base * (1.0 if reviewed else 0.8 if draft else 0.3 if superseded)

    Respects temporal query filters (include_superseded, as_of, historical).
    """
    if not candidates:
        return []

    parsed = [_extract_candidate_data(c) for c in candidates]
    results: list[RerankedSearchResult] = []

    weights = {
        "reviewed": 1.0,
        "draft": 0.8,
        "superseded": superseded_penalty,
    }

    for c in parsed:
        np = c["note_path"]
        status_str = str(c.get("status", "draft")).strip().lower()
        node = None
        if graph_store is not None and np:
            node = graph_store.get_node(np)
            if node:
                if str(node.status).strip().lower() == "superseded":
                    status_str = "superseded"
                elif status_str == "draft" and str(node.status).strip().lower() == "reviewed":
                    status_str = "reviewed"

        created_val = c.get("metadata", {}).get("created")
        superseded_val = c.get("metadata", {}).get("superseded_at")
        if node:
            if created_val is None:
                created_val = node.frontmatter.get("created") or node.mtime
            if superseded_val is None:
                superseded_val = node.frontmatter.get("superseded_at")

        factor = get_temporal_multiplier(
            status=status_str,
            include_superseded=include_superseded,
            as_of=as_of,
            created_at=created_val,
            superseded_at=superseded_val,
            historical=historical,
            custom_weights=weights,
        )

        if factor == 0.0 and not include_superseded and status_str == "superseded":
            continue

        base_s = c["rrf_score"]
        final_s = base_s * factor

        results.append(
            RerankedSearchResult(
                id=c["id"],
                note_path=c["note_path"],
                content=c["content"],
                header_path=c["header_path"],
                vector_rank=c["vector_rank"],
                bm25_rank=c["bm25_rank"],
                vector_score=c["vector_score"],
                vector_distance=c["vector_distance"],
                bm25_score=c["bm25_score"],
                rrf_score=base_s,
                graph_score=0.0,
                penalty_factor=factor,
                final_score=final_s,
                score=final_s,
                tags=c["tags"],
                status=status_str,
                metadata=c["metadata"],
                connected_hits=[],
            )
        )

    results.sort(key=lambda r: (-r.final_score, -r.rrf_score, r.id))
    if top_k is not None and top_k > 0:
        return results[:top_k]
    return results


def temporal_rerank(
    candidates: Sequence[HybridSearchResult | dict[str, Any] | Any],
    graph_store: SQLiteGraphStore | None = None,
    alpha: float = DEFAULT_RERANK_ALPHA,
    top_n: int = DEFAULT_TOP_N,
    top_k: int | None = None,
    superseded_penalty: float = DEFAULT_TEMPORAL_SUPERSEDED_PENALTY,
    *,
    include_superseded: bool = True,
    as_of: datetime | str | float | None = None,
    historical: bool = False,
) -> list[RerankedSearchResult]:
    """Execute graph re-ranking with temporal fact attenuation enabled by default."""
    return graph_rerank(
        candidates=candidates,
        graph_store=graph_store,
        alpha=alpha,
        top_n=top_n,
        top_k=top_k,
        superseded_penalty=superseded_penalty,
        include_superseded=include_superseded,
        as_of=as_of,
        historical=historical,
        temporal_decay=True,
    )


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
        include_superseded: bool = True,
        as_of: datetime | str | float | None = None,
        historical: bool = False,
        temporal_decay: bool = False,
    ) -> None:
        self.graph_store = graph_store
        self.alpha = alpha
        self.top_n = top_n
        self.superseded_penalty = superseded_penalty
        self.include_superseded = include_superseded
        self.as_of = as_of
        self.historical = historical
        self.temporal_decay = temporal_decay

    def rerank(
        self,
        candidates: Sequence[HybridSearchResult | dict[str, Any] | Any],
        top_k: int | None = None,
        alpha: float | None = None,
        top_n: int | None = None,
        superseded_penalty: float | None = None,
        include_superseded: bool | None = None,
        as_of: datetime | str | float | None = None,
        historical: bool | None = None,
        temporal_decay: bool | None = None,
    ) -> list[RerankedSearchResult]:
        """Execute graph-aware and temporal re-ranking over candidate results."""
        return graph_rerank(
            candidates=candidates,
            graph_store=self.graph_store,
            alpha=self.alpha if alpha is None else alpha,
            top_n=self.top_n if top_n is None else top_n,
            top_k=top_k,
            superseded_penalty=(
                self.superseded_penalty if superseded_penalty is None else superseded_penalty
            ),
            include_superseded=(
                self.include_superseded if include_superseded is None else include_superseded
            ),
            as_of=self.as_of if as_of is None else as_of,
            historical=self.historical if historical is None else historical,
            temporal_decay=(self.temporal_decay if temporal_decay is None else temporal_decay),
        )
