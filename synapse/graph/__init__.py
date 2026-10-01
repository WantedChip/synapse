"""Synapse graph package: wikilink parsing, link resolution, and topological graph operations."""

from synapse.graph.builder import (
    GraphBuilder,
    ResolvedLink,
    TagMatch,
    WikilinkMatch,
    WikilinkResolver,
    extract_context_snippet,
    extract_title_from_markdown,
    mask_code_spans,
    parse_inline_tags,
    parse_tags,
    parse_wikilinks,
    resolve_wikilink,
)
from synapse.graph.traverse import (
    compute_neighborhood_overlap,
    compute_shared_connections,
    expand_subgraph,
    get_1hop_neighbors,
    get_2hop_neighbors,
    get_k_hop_neighbors,
)
from synapse.models import Subgraph

__all__ = [
    "GraphBuilder",
    "ResolvedLink",
    "Subgraph",
    "TagMatch",
    "WikilinkMatch",
    "WikilinkResolver",
    "compute_neighborhood_overlap",
    "compute_shared_connections",
    "expand_subgraph",
    "extract_context_snippet",
    "extract_title_from_markdown",
    "get_1hop_neighbors",
    "get_2hop_neighbors",
    "get_k_hop_neighbors",
    "mask_code_spans",
    "parse_inline_tags",
    "parse_tags",
    "parse_wikilinks",
    "resolve_wikilink",
]
