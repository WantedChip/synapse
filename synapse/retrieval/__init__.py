"""Synapse retrieval package: BM25 lexical index, Reciprocal Rank Fusion, and hybrid search."""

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
from synapse.retrieval.rerank import (
    DEFAULT_RERANK_ALPHA,
    DEFAULT_SUPERSEDED_PENALTY,
    DEFAULT_TOP_N,
    GraphReranker,
    RerankedSearchResult,
    graph_rerank,
    rerank_by_graph,
)

__all__ = [
    "BM25",
    "BM25ChunkRecord",
    "BM25Index",
    "BM25SearchResult",
    "DEFAULT_RERANK_ALPHA",
    "DEFAULT_RRF_K",
    "DEFAULT_SUPERSEDED_PENALTY",
    "DEFAULT_TOP_N",
    "GraphReranker",
    "HybridRetriever",
    "HybridSearchResult",
    "RerankedSearchResult",
    "extract_searchable_tokens",
    "graph_rerank",
    "hybrid_search",
    "reciprocal_rank_fusion",
    "rerank_by_graph",
    "tokenize",
]
