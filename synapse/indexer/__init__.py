"""Synapse indexer package: frontmatter parser, metadata normalization, and header-aware chunker."""

from synapse.indexer.chunker import MarkdownChunker, chunk_markdown, count_tokens
from synapse.indexer.embedder import (
    Embedder,
    LocalEmbedder,
    OllamaEmbedder,
    get_optimal_device,
    resolve_cache_folder,
)
from synapse.indexer.frontmatter import (
    extract_frontmatter,
    normalize_aliases,
    normalize_links,
    normalize_metadata,
    normalize_status,
    normalize_tags,
    parse_frontmatter,
)
from synapse.indexer.pipeline import (
    IndexingPipeline,
    IndexSummary,
    Pipeline,
    compute_file_hash,
    is_ignored_path,
)
from synapse.indexer.watcher import (
    DebounceQueue,
    VaultEventHandler,
    VaultWatcher,
    Watcher,
)

__all__ = [
    "MarkdownChunker",
    "chunk_markdown",
    "count_tokens",
    "Embedder",
    "LocalEmbedder",
    "OllamaEmbedder",
    "get_optimal_device",
    "resolve_cache_folder",
    "parse_frontmatter",
    "extract_frontmatter",
    "normalize_metadata",
    "normalize_tags",
    "normalize_links",
    "normalize_aliases",
    "normalize_status",
    "IndexingPipeline",
    "Pipeline",
    "IndexSummary",
    "compute_file_hash",
    "is_ignored_path",
    "DebounceQueue",
    "VaultEventHandler",
    "VaultWatcher",
    "Watcher",
]
