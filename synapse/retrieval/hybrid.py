"""Reciprocal Rank Fusion (RRF) and hybrid search orchestrator."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from synapse.indexer.embedder import LocalEmbedder
from synapse.retrieval.bm25 import BM25Index, BM25SearchResult
from synapse.storage.vector import LanceVectorStore, VectorSearchResult

if TYPE_CHECKING:
    from synapse.storage.graph_store import SQLiteGraphStore


logger = logging.getLogger(__name__)

DEFAULT_RRF_K = 60


class HybridSearchResult(BaseModel):
    """
    Fused candidate result merging dense vector similarity and sparse BM25 lexical scores.

    Contains full intermediate ranking details, raw channel scores, and normalized
    fused score in [0.0, 1.0].
    """

    id: str
    note_path: str
    content: str
    header_path: str | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    vector_score: float | None = None
    vector_distance: float | None = None
    bm25_score: float | None = None
    score: float
    raw_score: float = 0.0
    tags: list[str] = Field(default_factory=list)
    status: str = "draft"
    metadata: dict[str, Any] = Field(default_factory=dict)


def reciprocal_rank_fusion(
    vector_results: Sequence[VectorSearchResult] | None = None,
    bm25_results: Sequence[BM25SearchResult] | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    top_k: int | None = None,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[HybridSearchResult]:
    """
    Merge and re-rank candidate lists using Reciprocal Rank Fusion (RRF).

    Formula:
        RRF_Score(d) = sum_{m in M} w_m / (k + r_m(d))

    where M is the set of channels, r_m(d) is the 1-based rank of document d in channel m,
    and k is the smoothing constant (default 60). Scores are normalized into [0.0, 1.0]
    relative to the theoretical maximum score.

    Args:
        vector_results: Candidates from dense vector similarity search.
        bm25_results: Candidates from BM25 sparse keyword search.
        rrf_k: Smoothing constant k (default 60).
        top_k: Optional maximum number of fused results to return.
        vector_weight: Multiplier weight for vector channel contributions.
        bm25_weight: Multiplier weight for BM25 channel contributions.

    Returns:
        List of HybridSearchResult models sorted descending by fused score.
    """
    v_list = list(vector_results) if vector_results is not None else []
    b_list = list(bm25_results) if bm25_results is not None else []

    if not v_list and not b_list:
        return []

    # Calculate theoretical maximum score based on channels provided
    max_theoretical = 0.0
    if vector_results is not None:
        max_theoretical += vector_weight / (rrf_k + 1.0)
    if bm25_results is not None:
        max_theoretical += bm25_weight / (rrf_k + 1.0)

    # Fallback guard if both were None or weights <= 0
    if max_theoretical <= 0.0:
        max_theoretical = 1.0 / (rrf_k + 1.0)

    candidates: dict[str, dict[str, Any]] = {}

    # 1. Process vector results (1-based rank)
    for rank, vr in enumerate(v_list, start=1):
        cid = vr.id
        contrib = vector_weight / (rrf_k + rank)
        candidates[cid] = {
            "id": cid,
            "note_path": vr.note_path,
            "content": vr.content,
            "header_path": vr.header_path,
            "vector_rank": rank,
            "bm25_rank": None,
            "vector_score": vr.score,
            "vector_distance": vr.distance,
            "bm25_score": None,
            "raw_score": contrib,
            "tags": list(vr.tags),
            "status": vr.status,
            "metadata": {},
        }

    # 2. Process BM25 results (1-based rank)
    for rank, br in enumerate(b_list, start=1):
        cid = br.id
        contrib = bm25_weight / (rrf_k + rank)
        if cid in candidates:
            c = candidates[cid]
            c["bm25_rank"] = rank
            c["bm25_score"] = br.score
            c["raw_score"] += contrib
            if not c.get("header_path") and br.header_path:
                c["header_path"] = br.header_path
            if br.metadata:
                c["metadata"].update(br.metadata)
        else:
            # Disjoint candidate only present in BM25
            tags = list(br.metadata.get("tags", [])) if br.metadata else []
            status = str(br.metadata.get("status", "draft")) if br.metadata else "draft"
            candidates[cid] = {
                "id": cid,
                "note_path": br.note_path,
                "content": br.content,
                "header_path": br.header_path,
                "vector_rank": None,
                "bm25_rank": rank,
                "vector_score": None,
                "vector_distance": None,
                "bm25_score": br.score,
                "raw_score": contrib,
                "tags": tags,
                "status": status,
                "metadata": dict(br.metadata) if br.metadata else {},
            }

    # 3. Normalize scores into [0.0, 1.0] interval
    results: list[HybridSearchResult] = []
    for c in candidates.values():
        raw = float(c["raw_score"])
        norm_score = min(1.0, max(0.0, raw / max_theoretical))
        c["score"] = norm_score
        results.append(HybridSearchResult(**c))

    # 4. Sort descending by score, breaking ties by chunk ID
    results.sort(key=lambda r: (-r.score, r.id))

    if top_k is not None and top_k > 0:
        return results[:top_k]
    return results


def hybrid_search(
    query: str,
    top_k: int = 10,
    vector_store: LanceVectorStore | None = None,
    bm25_index: BM25Index | None = None,
    embedder: LocalEmbedder | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
    status: str | None = None,
    note_path: str | None = None,
    channel_limit: int | None = None,
    graph_store: SQLiteGraphStore | None = None,
    rerank_alpha: float = 0.25,
    include_superseded: bool = True,
    as_of: datetime | str | float | None = None,
    historical: bool = False,
    temporal_decay: bool = True,
    superseded_penalty: float = 0.3,
) -> list[HybridSearchResult]:
    """
    Execute unified hybrid search across vector and BM25 lexical channels with RRF.

    Retrieves candidates from both systems without dropping disjoint matches, merges
    them according to Reciprocal Rank Fusion, applies temporal fact attenuation
    (70% penalty for superseded notes unless historical), and optionally applies graph
    centrality re-ranking if a graph_store is provided.

    Args:
        query: User search query string.
        top_k: Maximum number of merged results to return.
        vector_store: Optional LanceVectorStore instance for dense vector similarity.
        bm25_index: Optional BM25Index instance for sparse keyword search.
        embedder: LocalEmbedder instance (required if vector_store is provided).
        rrf_k: Reciprocal Rank Fusion smoothing parameter (default 60).
        vector_weight: Weight multiplier for vector channel scores.
        bm25_weight: Weight multiplier for BM25 channel scores.
        status: Optional note status filter (e.g. 'draft', 'reviewed').
        note_path: Optional note path filter.
        channel_limit: Number of candidates to fetch per channel before fusion.
        graph_store: Optional SQLiteGraphStore for topological centrality re-ranking.
        rerank_alpha: Weight for graph score during re-ranking (default 0.25).
        include_superseded: If False, filters out superseded notes entirely.
        as_of: Optional point-in-time timestamp for historical queries.
        historical: If True, retrieves historical context without supersession penalty.
        temporal_decay: Whether to apply temporal attenuation (default True).
        superseded_penalty: Penalty multiplier for superseded notes (default 0.3).

    Returns:
        List of HybridSearchResult models sorted by fused score.
    """
    if top_k <= 0 or not query or not query.strip():
        return []

    if vector_store is None and bm25_index is None:
        return []

    fetch_k = channel_limit if channel_limit is not None else max(top_k * 3, 20)

    # 1. Vector Search Channel
    vector_results: list[VectorSearchResult] | None = None
    if vector_store is not None:
        if embedder is None:
            raise ValueError("An embedder instance must be provided when vector_store is supplied.")
        query_vector = embedder.embed_query(query)
        vector_results = vector_store.search(
            query_vector=query_vector,
            limit=fetch_k,
            status=status,
            note_path=note_path,
        )

    # 2. BM25 Lexical Channel
    bm25_results: list[BM25SearchResult] | None = None
    if bm25_index is not None:
        bm25_results = bm25_index.search(
            query=query,
            top_k=fetch_k,
            status=status,
            note_path=note_path,
        )

    # 3. Fuse channels using RRF
    fused_results = reciprocal_rank_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        rrf_k=rrf_k,
        top_k=fetch_k if (graph_store is not None or temporal_decay) else top_k,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
    )

    # 4. Graph-aware re-ranking or temporal attenuation
    if graph_store is not None and fused_results:
        from synapse.retrieval.rerank import graph_rerank

        reranked = graph_rerank(
            candidates=fused_results,
            graph_store=graph_store,
            alpha=rerank_alpha,
            top_k=top_k,
            superseded_penalty=superseded_penalty,
            include_superseded=include_superseded,
            as_of=as_of,
            historical=historical,
            temporal_decay=temporal_decay,
        )
        return list(reranked)

    if temporal_decay and fused_results:
        from synapse.retrieval.rerank import apply_temporal_attenuation

        attenuated = apply_temporal_attenuation(
            candidates=fused_results,
            graph_store=graph_store,
            include_superseded=include_superseded,
            as_of=as_of,
            historical=historical,
            superseded_penalty=superseded_penalty,
            top_k=top_k,
        )
        return list(attenuated)

    return fused_results


class HybridRetriever:
    """
    Stateful retriever combining dense vector search and BM25 lexical search.

    Wraps vector and BM25 indices into a unified query interface.
    """

    def __init__(
        self,
        vector_store: LanceVectorStore | None = None,
        bm25_index: BM25Index | None = None,
        embedder: LocalEmbedder | None = None,
        graph_store: SQLiteGraphStore | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
        rerank_alpha: float = 0.25,
        include_superseded: bool = True,
        temporal_decay: bool = True,
        superseded_penalty: float = 0.3,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder
        self.graph_store = graph_store
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.rerank_alpha = rerank_alpha
        self.include_superseded = include_superseded
        self.temporal_decay = temporal_decay
        self.superseded_penalty = superseded_penalty

    def search(
        self,
        query: str,
        top_k: int = 10,
        status: str | None = None,
        note_path: str | None = None,
        channel_limit: int | None = None,
        graph_store: SQLiteGraphStore | None = None,
        rerank_alpha: float | None = None,
        include_superseded: bool | None = None,
        as_of: datetime | str | float | None = None,
        historical: bool = False,
        temporal_decay: bool | None = None,
        superseded_penalty: float | None = None,
    ) -> list[HybridSearchResult]:
        """Execute hybrid search using configured stores and parameters."""
        effective_graph = self.graph_store if graph_store is None else graph_store
        effective_alpha = self.rerank_alpha if rerank_alpha is None else rerank_alpha
        effective_inc = (
            self.include_superseded if include_superseded is None else include_superseded
        )
        effective_temp = self.temporal_decay if temporal_decay is None else temporal_decay
        effective_pen = (
            self.superseded_penalty if superseded_penalty is None else superseded_penalty
        )
        return hybrid_search(
            query=query,
            top_k=top_k,
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
            embedder=self.embedder,
            graph_store=effective_graph,
            rrf_k=self.rrf_k,
            vector_weight=self.vector_weight,
            bm25_weight=self.bm25_weight,
            status=status,
            note_path=note_path,
            channel_limit=channel_limit,
            rerank_alpha=effective_alpha,
            include_superseded=effective_inc,
            as_of=as_of,
            historical=historical,
            temporal_decay=effective_temp,
            superseded_penalty=effective_pen,
        )
