"""Unified indexing pipeline coordinating chunker, embedder, vector, and graph stores."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from synapse.config import SynapseConfig, load_config
from synapse.graph.builder import GraphBuilder
from synapse.indexer.chunker import MarkdownChunker
from synapse.indexer.embedder import LocalEmbedder
from synapse.indexer.frontmatter import parse_frontmatter
from synapse.models import IndexState
from synapse.storage.graph_store import SQLiteGraphStore, _normalize_path
from synapse.storage.vector import LanceVectorStore

logger = logging.getLogger(__name__)

# Default folders to ignore during indexing
DEFAULT_IGNORED_FOLDERS = {".git", ".obsidian", ".trash", "trash", ".synapse"}


def is_ignored_path(
    path: Path | str,
    vault_root: Path,
    ignored_folders: Sequence[str] | None = None,
) -> bool:
    """
    Determine if a file or directory path falls within an ignored directory.

    Args:
        path: Path to check (absolute or relative to vault).
        vault_root: Root path of the vault.
        ignored_folders: Optional collection of directory names to ignore.

    Returns:
        True if path is inside an ignored directory, False otherwise.
    """
    try:
        rel = Path(path).resolve().relative_to(vault_root.resolve())
    except (ValueError, RuntimeError):
        rel = Path(path)

    ignored_set = set(DEFAULT_IGNORED_FOLDERS)
    if ignored_folders:
        for f in ignored_folders:
            clean = f.lower().strip("/\\")
            if clean:
                ignored_set.add(clean)

    for part in rel.parts:
        clean_part = part.lower().strip("/\\")
        if clean_part in ignored_set:
            return True
    return False


def compute_file_hash(content: str) -> str:
    """Compute SHA-256 hash of note text content for change detection."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class IndexSummary(BaseModel):
    """Summary statistics returned by a full or batch vault indexing run."""

    notes_processed: int = 0
    notes_skipped: int = 0
    chunks_created: int = 0
    edges_created: int = 0
    duration: float = 0.0
    errors: list[str] = Field(default_factory=list)


class IndexingPipeline:
    """
    Unified indexing pipeline for Synapse.

    Coordinates document chunking, semantic embedding generation, vector table upsert
    into LanceDB, and relationship graph synchronization into SQLite.
    """

    def __init__(
        self,
        config: SynapseConfig | None = None,
        vault_path: Path | str | None = None,
        database_dir: Path | str | None = None,
        chunker: MarkdownChunker | None = None,
        embedder: LocalEmbedder | None = None,
        vector_store: LanceVectorStore | None = None,
        graph_store: SQLiteGraphStore | None = None,
        graph_builder: GraphBuilder | None = None,
    ) -> None:
        """
        Initialize the indexing pipeline with dependency injection support.

        Args:
            config: Optional pre-loaded SynapseConfig instance.
            vault_path: Optional explicit vault path override.
            database_dir: Optional explicit database directory override.
            chunker: Optional injected MarkdownChunker instance.
            embedder: Optional injected LocalEmbedder instance.
            vector_store: Optional injected LanceVectorStore instance.
            graph_store: Optional injected SQLiteGraphStore instance.
            graph_builder: Optional injected GraphBuilder instance.
        """
        # Resolve configuration
        if config is not None:
            self.config = config
        elif vault_path is not None:
            kwargs: dict[str, Any] = {"vault_path": Path(vault_path)}
            if database_dir is not None:
                kwargs["database_dir"] = Path(database_dir)
            self.config = load_config(**kwargs)
        else:
            self.config = load_config()

        self.vault_path: Path = self.config.vault_path.resolve()
        self.database_dir: Path = self.config.database_dir.resolve()
        self.database_dir.mkdir(parents=True, exist_ok=True)

        # Coordinate components with dependency injection
        self.chunker: MarkdownChunker = chunker or MarkdownChunker()
        self.embedder: LocalEmbedder = embedder or LocalEmbedder(model_name=self.config.model_name)
        self.vector_store: LanceVectorStore = vector_store or LanceVectorStore(
            database_dir=self.database_dir
        )
        self.graph_store: SQLiteGraphStore = graph_store or SQLiteGraphStore(
            database_dir=self.database_dir
        )
        self.graph_builder: GraphBuilder = graph_builder or GraphBuilder(
            graph_store=self.graph_store
        )

        self._lock = threading.RLock()
        self._state_file = self.database_dir / "index_state.json"
        self.index_state: IndexState = self._load_state()

    def _load_state(self) -> IndexState:
        """Load persistent IndexState from disk if present, or initialize a fresh state."""
        if self._state_file.is_file():
            try:
                content = self._state_file.read_text(encoding="utf-8")
                return IndexState.model_validate_json(content)
            except Exception as e:
                logger.warning(f"Could not load existing index_state.json, initializing fresh: {e}")
        return IndexState()

    def save_state(self) -> None:
        """Persist current IndexState to disk."""
        try:
            self._state_file.write_text(
                self.index_state.model_dump_json(indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning(f"Failed to persist index_state.json: {e}")

    def _normalize_rel_path(self, relative_path: str | Path) -> str:
        """Normalize an input path to a vault-relative path using forward slashes."""
        p = Path(relative_path)
        if p.is_absolute():
            try:
                rel = p.resolve().relative_to(self.vault_path)
                return _normalize_path(str(rel))
            except ValueError:
                pass
        return _normalize_path(str(relative_path))

    def _scan_vault_files(self) -> list[Path]:
        """Scan vault recursively for all valid, non-ignored markdown files."""
        if not self.vault_path.is_dir():
            return []

        md_files: list[Path] = []
        for file_path in self.vault_path.rglob("*.md"):
            if file_path.is_file() and not is_ignored_path(
                file_path, self.vault_path, self.config.ignored_folders
            ):
                md_files.append(file_path)
        return md_files

    def index_all(self, force: bool = False) -> IndexSummary:
        """
        Perform a full vault scan and indexing bootstrap.

        Discovers all markdown files in the vault (skipping ignored folders),
        detects deletions from prior indexing states, generates embeddings,
        populates LanceDB and SQLite, and returns execution summary statistics.

        Args:
            force: If True, reindexes all files regardless of stored content hashes.

        Returns:
            IndexSummary with counts of processed notes, chunks, edges, and duration.
        """
        with self._lock:
            start_time = time.monotonic()
            self.index_state.status = "indexing"
            errors: list[str] = []
            notes_processed = 0
            notes_skipped = 0
            chunks_created_in_run = 0

            # 1. Discover all current markdown files in the vault
            current_files = self._scan_vault_files()
            current_rel_paths = [self._normalize_rel_path(p) for p in current_files]
            current_rel_set = set(current_rel_paths)

            # Update link resolver index with all known notes in the vault
            self.graph_builder.set_vault_index(current_rel_paths)

            # 2. Reconcile deletions: remove any notes previously indexed that no longer exist
            previous_notes = list(self.index_state.note_hashes.keys())
            for old_note in previous_notes:
                if old_note not in current_rel_set:
                    try:
                        self.remove_file(old_note)
                    except Exception as e:
                        err = f"Error removing deleted note '{old_note}': {e}"
                        logger.error(err)
                        errors.append(err)

            # 3. Process each discovered markdown file
            for file_path in current_files:
                rel_path = self._normalize_rel_path(file_path)
                try:
                    content = file_path.read_text(encoding="utf-8")
                    content_hash = compute_file_hash(content)

                    # Check if note has changed when force=False
                    if not force and self.index_state.note_hashes.get(rel_path) == content_hash:
                        notes_skipped += 1
                        continue

                    mtime = file_path.stat().st_mtime
                    metadata, _ = parse_frontmatter(content)
                    chunks = self.chunker.chunk(
                        content=content, note_path=rel_path, metadata=metadata
                    )

                    if chunks:
                        self.embedder.embed_chunks(chunks)

                    self.vector_store.upsert_note_chunks(
                        note_path=rel_path, chunks=chunks, mtime=mtime
                    )
                    chunks_created_in_run += len(chunks)

                    self.graph_builder.build_note(
                        note_path=rel_path,
                        content=content,
                        mtime=mtime,
                        store=self.graph_store,
                    )

                    self.index_state.update_note_hash(rel_path, content_hash)
                    notes_processed += 1

                except Exception as e:
                    err = f"Error indexing note '{rel_path}': {e}"
                    logger.error(err, exc_info=True)
                    errors.append(err)

            # 4. Finalize state statistics
            total_nodes = self.graph_store.count_nodes()
            total_edges = self.graph_store.count_edges()
            total_chunks = self.vector_store.count()
            duration = time.monotonic() - start_time

            self.index_state.last_indexed_at = datetime.now(UTC)
            self.index_state.indexed_notes_count = total_nodes
            self.index_state.indexed_chunks_count = total_chunks
            self.index_state.indexed_edges_count = total_edges
            self.index_state.status = "error" if errors else "idle"
            self.index_state.error_message = "; ".join(errors) if errors else None
            self.save_state()

            return IndexSummary(
                notes_processed=notes_processed,
                notes_skipped=notes_skipped,
                chunks_created=chunks_created_in_run,
                edges_created=total_edges,
                duration=duration,
                errors=errors,
            )

    def index_file(self, relative_path: str) -> bool:
        """
        Incrementally index or reindex a single markdown note.

        Parses frontmatter, extracts semantic chunks, computes embeddings,
        upserts chunk vectors into LanceDB, and synchronizes node metadata
        and outgoing relationship edges in SQLite.

        Args:
            relative_path: Relative or absolute path to the note file.

        Returns:
            True if the file was successfully indexed, False if skipped/removed.
        """
        with self._lock:
            rel_path = self._normalize_rel_path(relative_path)
            abs_path = (self.vault_path / rel_path).resolve()

            # If file does not exist on disk, treat as deletion
            if not abs_path.is_file():
                self.remove_file(rel_path)
                return False

            # Check if file falls within ignored directories
            if is_ignored_path(abs_path, self.vault_path, self.config.ignored_folders):
                return False

            if not rel_path.lower().endswith(".md"):
                return False

            try:
                content = abs_path.read_text(encoding="utf-8")
                mtime = abs_path.stat().st_mtime
                content_hash = compute_file_hash(content)

                # Update link resolver index with this note
                self.graph_builder.resolver.exact_paths.add(rel_path)
                self.graph_builder.resolver.lower_paths[rel_path.lower()] = rel_path
                stem = Path(rel_path).stem
                self.graph_builder.resolver.stem_map.setdefault(stem, []).append(rel_path)
                self.graph_builder.resolver.lower_stem_map.setdefault(stem.lower(), []).append(
                    rel_path
                )

                # 1. Parse frontmatter and chunk
                metadata, _ = parse_frontmatter(content)
                chunks = self.chunker.chunk(content=content, note_path=rel_path, metadata=metadata)

                # 2. Compute embeddings
                if chunks:
                    self.embedder.embed_chunks(chunks)

                # 3. Upsert to LanceDB vector table
                self.vector_store.upsert_note_chunks(note_path=rel_path, chunks=chunks, mtime=mtime)

                # 4. Synchronize SQLite graph nodes and edges
                self.graph_builder.build_note(
                    note_path=rel_path,
                    content=content,
                    mtime=mtime,
                    store=self.graph_store,
                )

                # 5. Update index state
                self.index_state.update_note_hash(rel_path, content_hash)
                self.index_state.indexed_notes_count = self.graph_store.count_nodes()
                self.index_state.indexed_chunks_count = self.vector_store.count()
                self.index_state.indexed_edges_count = self.graph_store.count_edges()
                self.index_state.last_indexed_at = datetime.now(UTC)
                self.save_state()
                return True

            except Exception as e:
                logger.error(
                    f"Error during incremental index_file('{rel_path}'): {e}",
                    exc_info=True,
                )
                raise

    def remove_file(self, relative_path: str) -> bool:
        """
        Handle note deletion by purging vectors and graph records and recording a tombstone.

        Deletes all chunk embeddings from LanceDB by `note_path`, removes the note
        node and all its connected edges from SQLite, and updates IndexState tombstones.

        Args:
            relative_path: Relative or absolute path to the deleted note.

        Returns:
            True after successful cleanup.
        """
        with self._lock:
            rel_path = self._normalize_rel_path(relative_path)

            # 1. Purge chunks from LanceDB
            self.vector_store.delete_by_note_path(rel_path)

            # 2. Purge node and edges from SQLite
            self.graph_store.remove_note_graph(rel_path)

            # 3. Record tombstone in IndexState
            self.index_state.add_tombstone(rel_path)
            self.index_state.indexed_notes_count = self.graph_store.count_nodes()
            self.index_state.indexed_chunks_count = self.vector_store.count()
            self.index_state.indexed_edges_count = self.graph_store.count_edges()
            self.index_state.last_indexed_at = datetime.now(UTC)
            self.save_state()
            return True


# Canonical alias
Pipeline = IndexingPipeline
