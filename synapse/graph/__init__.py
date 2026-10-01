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

__all__ = [
    "GraphBuilder",
    "ResolvedLink",
    "TagMatch",
    "WikilinkMatch",
    "WikilinkResolver",
    "extract_context_snippet",
    "extract_title_from_markdown",
    "mask_code_spans",
    "parse_inline_tags",
    "parse_tags",
    "parse_wikilinks",
    "resolve_wikilink",
]
