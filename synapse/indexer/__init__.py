"""Synapse indexer package: frontmatter parser, metadata normalization, and header-aware chunker."""

from synapse.indexer.chunker import MarkdownChunker, chunk_markdown, count_tokens
from synapse.indexer.frontmatter import (
    extract_frontmatter,
    normalize_aliases,
    normalize_links,
    normalize_metadata,
    normalize_status,
    normalize_tags,
    parse_frontmatter,
)

__all__ = [
    "MarkdownChunker",
    "chunk_markdown",
    "count_tokens",
    "parse_frontmatter",
    "extract_frontmatter",
    "normalize_metadata",
    "normalize_tags",
    "normalize_links",
    "normalize_aliases",
    "normalize_status",
]
