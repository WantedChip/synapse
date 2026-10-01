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

__all__ = [
    "BM25",
    "BM25ChunkRecord",
    "BM25Index",
    "BM25SearchResult",
    "DEFAULT_RRF_K",
    "HybridRetriever",
    "HybridSearchResult",
    "extract_searchable_tokens",
    "hybrid_search",
    "reciprocal_rank_fusion",
    "tokenize",
]
