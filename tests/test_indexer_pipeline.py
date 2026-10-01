"""Unit and integration tests for indexing pipeline, debounce queue, and vault watcher."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from watchdog.events import (
    DirModifiedEvent,
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
    FileMovedEvent,
)

from synapse.config import SynapseConfig
from synapse.indexer.embedder import LocalEmbedder
from synapse.indexer.pipeline import (
    IndexingPipeline,
    IndexSummary,
    compute_file_hash,
    is_ignored_path,
)
from synapse.indexer.watcher import DebounceQueue, VaultEventHandler, VaultWatcher
from synapse.storage.graph_store import SQLiteGraphStore
from synapse.storage.vector import LanceVectorStore


def deterministic_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic embedding generator producing 384-dimensional vectors for testing."""
    return [[0.05] * 384 for _ in texts]


@pytest.fixture
def mock_embedder() -> LocalEmbedder:
    """Fixture providing a mock embedder with zero network calls."""
    return LocalEmbedder(embed_fn=deterministic_embed_fn)


@pytest.fixture
def test_vault(tmp_path: Path) -> Path:
    """Fixture providing a sample Obsidian vault directory structure."""
    vault = tmp_path / "vault"
    vault.mkdir()

    # Root notes
    (vault / "Alpha.md").write_text(
        "---\ntitle: Alpha Note\ntags:\n  - project/synapse\nstatus: reviewed\n---\n"
        "# Alpha Note\n\nThis is alpha note referencing [[Beta]] and [[Gamma#Section]].\n",
        encoding="utf-8",
    )
    (vault / "Beta.md").write_text(
        "---\ntitle: Beta Note\ntags:\n  - backend\nstatus: draft\n---\n"
        "# Beta Note\n\nBeta links to [[subfolder/Gamma]].\n",
        encoding="utf-8",
    )

    # Subfolder notes
    sub = vault / "subfolder"
    sub.mkdir()
    (sub / "Gamma.md").write_text(
        "---\ntitle: Gamma Note\ntags:\n  - core\n---\n"
        "# Gamma Note\n\n## Section\nContent inside Gamma's section with #inline-tag.\n",
        encoding="utf-8",
    )

    # Ignored directories and non-markdown files
    obsidian_dir = vault / ".obsidian"
    obsidian_dir.mkdir()
    (obsidian_dir / "workspace.json").write_text("{}", encoding="utf-8")
    (obsidian_dir / "ignore_me.md").write_text("# Ignored", encoding="utf-8")

    git_dir = vault / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("dummy git config", encoding="utf-8")

    trash_dir = vault / ".trash"
    trash_dir.mkdir()
    (trash_dir / "Discarded.md").write_text("# Discarded", encoding="utf-8")

    synapse_dir = vault / ".synapse"
    synapse_dir.mkdir()
    (synapse_dir / "cache.md").write_text("# Cache", encoding="utf-8")

    # Non-markdown asset
    (vault / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    return vault


@pytest.fixture
def pipeline(test_vault: Path, tmp_path: Path, mock_embedder: LocalEmbedder) -> IndexingPipeline:
    """Fixture creating an IndexingPipeline attached to test_vault and temporary DBs."""
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    config = SynapseConfig(vault_path=test_vault, database_dir=db_dir)
    vector_store = LanceVectorStore(database_dir=db_dir)
    graph_store = SQLiteGraphStore(database_dir=db_dir)

    return IndexingPipeline(
        config=config,
        embedder=mock_embedder,
        vector_store=vector_store,
        graph_store=graph_store,
    )


# ---------------------------------------------------------------------------
# Path filtering & Utility Unit Tests
# ---------------------------------------------------------------------------


def test_is_ignored_path(test_vault: Path) -> None:
    """Verify path filtering correctly identifies ignored folders and non-ignored paths."""
    # Ignored directories
    assert is_ignored_path(test_vault / ".obsidian" / "workspace.json", test_vault)
    assert is_ignored_path(test_vault / ".obsidian" / "note.md", test_vault)
    assert is_ignored_path(test_vault / ".git" / "HEAD", test_vault)
    assert is_ignored_path(test_vault / ".trash" / "Old.md", test_vault)
    assert is_ignored_path(test_vault / "trash" / "Old.md", test_vault)
    assert is_ignored_path(test_vault / ".synapse" / "worktree" / "file.md", test_vault)
    assert is_ignored_path(test_vault / "sub" / ".trash" / "file.md", test_vault)

    # Valid vault notes
    assert not is_ignored_path(test_vault / "Alpha.md", test_vault)
    assert not is_ignored_path(test_vault / "subfolder" / "Gamma.md", test_vault)
    assert not is_ignored_path(test_vault / "trash.md", test_vault)  # Note named trash.md is valid

    # Custom ignored folders
    custom_ignored = ["archive", "templates"]
    assert is_ignored_path(test_vault / "archive" / "doc.md", test_vault, custom_ignored)
    assert is_ignored_path(test_vault / "templates" / "tpl.md", test_vault, custom_ignored)
    assert not is_ignored_path(test_vault / "notes" / "doc.md", test_vault, custom_ignored)


def test_compute_file_hash() -> None:
    """Verify content hashing produces stable, deterministic SHA-256 digests."""
    h1 = compute_file_hash("test content")
    h2 = compute_file_hash("test content")
    h3 = compute_file_hash("different content")

    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 64


def test_index_summary_model() -> None:
    """Verify IndexSummary data model defaults and serialization."""
    summary = IndexSummary(notes_processed=5, chunks_created=12, edges_created=8, duration=0.42)
    assert summary.notes_processed == 5
    assert summary.chunks_created == 12
    assert summary.edges_created == 8
    assert summary.duration == 0.42
    assert summary.notes_skipped == 0
    assert summary.errors == []


# ---------------------------------------------------------------------------
# Pipeline Full Crawl & Incremental Indexing Tests
# ---------------------------------------------------------------------------


def test_pipeline_index_all_full_crawl(pipeline: IndexingPipeline, test_vault: Path) -> None:
    """Test full vault crawl (index_all) indexing all markdown files and ignoring others."""
    summary = pipeline.index_all(force=True)

    # Should process Alpha.md, Beta.md, and subfolder/Gamma.md (3 valid notes)
    assert summary.notes_processed == 3
    assert summary.notes_skipped == 0
    assert summary.chunks_created >= 3
    assert summary.edges_created > 0
    assert summary.duration >= 0
    assert summary.errors == []

    # LanceDB checks
    assert pipeline.vector_store.count() >= 3
    alpha_chunks = pipeline.vector_store.get_by_note_path("Alpha.md")
    assert len(alpha_chunks) > 0
    assert "project/synapse" in alpha_chunks[0].tags
    assert alpha_chunks[0].status == "reviewed"

    gamma_chunks = pipeline.vector_store.get_by_note_path("subfolder/Gamma.md")
    assert len(gamma_chunks) > 0

    # SQLite checks
    assert pipeline.graph_store.count_nodes() == 3
    alpha_node = pipeline.graph_store.get_node("Alpha.md")
    assert alpha_node is not None
    assert alpha_node.title == "Alpha Note"
    assert alpha_node.status == "reviewed"

    gamma_node = pipeline.graph_store.get_node("subfolder/Gamma.md")
    assert gamma_node is not None

    # Edge checks: Alpha links to Beta and Gamma
    alpha_links = pipeline.graph_store.get_outgoing_links("Alpha.md", edge_type="wikilink")
    target_ids = {edge.target_id for edge in alpha_links}
    assert "Beta.md" in target_ids
    assert "subfolder/Gamma.md" in target_ids

    # Ignored files must not be indexed
    assert pipeline.graph_store.get_node(".obsidian/ignore_me.md") is None
    assert pipeline.graph_store.get_node(".trash/Discarded.md") is None
    assert pipeline.graph_store.get_node(".synapse/cache.md") is None
    assert len(pipeline.vector_store.get_by_note_path(".obsidian/ignore_me.md")) == 0

    # State checks
    assert pipeline.index_state.indexed_notes_count == 3
    assert pipeline.index_state.indexed_chunks_count >= 3
    assert "Alpha.md" in pipeline.index_state.note_hashes
    assert pipeline.index_state.status == "idle"


def test_pipeline_index_all_skip_unchanged(pipeline: IndexingPipeline) -> None:
    """Verify index_all(force=False) skips reindexing notes when content hash is unchanged."""
    first_summary = pipeline.index_all(force=True)
    assert first_summary.notes_processed == 3

    # Second crawl without force: all files are unchanged
    second_summary = pipeline.index_all(force=False)
    assert second_summary.notes_processed == 0
    assert second_summary.notes_skipped == 3

    # Force=True reindexes all files
    third_summary = pipeline.index_all(force=True)
    assert third_summary.notes_processed == 3
    assert third_summary.notes_skipped == 0


def test_pipeline_index_all_reconcile_offline_deletion(
    pipeline: IndexingPipeline, test_vault: Path
) -> None:
    """Verify index_all detects and purges files removed from vault while Synapse was offline."""
    pipeline.index_all(force=True)
    assert pipeline.graph_store.get_node("Beta.md") is not None
    assert len(pipeline.vector_store.get_by_note_path("Beta.md")) > 0

    # Delete Beta.md directly on disk
    (test_vault / "Beta.md").unlink()

    # Re-run index_all
    summary = pipeline.index_all(force=False)
    assert summary.notes_skipped == 2  # Alpha.md and subfolder/Gamma.md unchanged

    # Beta.md must be completely purged from both stores and marked as tombstone
    assert pipeline.graph_store.get_node("Beta.md") is None
    assert len(pipeline.vector_store.get_by_note_path("Beta.md")) == 0
    assert "Beta.md" in pipeline.index_state.tombstones
    assert "Beta.md" not in pipeline.index_state.note_hashes


def test_pipeline_incremental_single_note_update(
    pipeline: IndexingPipeline, test_vault: Path
) -> None:
    """Verify index_file updates LanceDB and SQLite for a single note without affecting others."""
    pipeline.index_all(force=True)
    initial_gamma_chunks = pipeline.vector_store.get_by_note_path("subfolder/Gamma.md")

    # Modify Alpha.md to link to Gamma only, changing content and tags
    new_alpha_content = (
        "---\ntitle: Updated Alpha\ntags:\n  - updated\nstatus: draft\n---\n"
        "# Updated Alpha\n\nOnly linking to [[subfolder/Gamma]] now.\n"
    )
    (test_vault / "Alpha.md").write_text(new_alpha_content, encoding="utf-8")

    # Incrementally reindex Alpha.md
    res = pipeline.index_file("Alpha.md")
    assert res is True

    # Alpha node and edges updated
    alpha_node = pipeline.graph_store.get_node("Alpha.md")
    assert alpha_node is not None
    assert alpha_node.title == "Updated Alpha"
    assert alpha_node.status == "draft"

    alpha_links = pipeline.graph_store.get_outgoing_links("Alpha.md", edge_type="wikilink")
    target_ids = {e.target_id for e in alpha_links}
    assert "subfolder/Gamma.md" in target_ids
    assert "Beta.md" not in target_ids  # Obsolete edge removed!

    # Alpha chunks updated in LanceDB
    alpha_chunks = pipeline.vector_store.get_by_note_path("Alpha.md")
    assert len(alpha_chunks) > 0
    assert "Updated Alpha" in alpha_chunks[0].content
    assert "updated" in alpha_chunks[0].tags

    # Gamma chunks remained completely untouched
    current_gamma_chunks = pipeline.vector_store.get_by_note_path("subfolder/Gamma.md")
    assert len(current_gamma_chunks) == len(initial_gamma_chunks)
    assert current_gamma_chunks[0].content == initial_gamma_chunks[0].content


def test_pipeline_file_deletion_purging(pipeline: IndexingPipeline, test_vault: Path) -> None:
    """Verify remove_file purges chunks from LanceDB, node/edges from SQLite, and adds tombstone."""
    pipeline.index_all(force=True)
    assert pipeline.graph_store.get_node("Beta.md") is not None
    assert len(pipeline.vector_store.get_by_note_path("Beta.md")) > 0

    # Delete Beta.md via pipeline
    (test_vault / "Beta.md").unlink()
    success = pipeline.remove_file("Beta.md")
    assert success is True

    # LanceDB chunks purged
    assert pipeline.vector_store.get_by_note_path("Beta.md") == []

    # SQLite node and edges purged
    assert pipeline.graph_store.get_node("Beta.md") is None
    assert pipeline.graph_store.get_outgoing_links("Beta.md") == []

    # IndexState records tombstone
    assert "Beta.md" in pipeline.index_state.tombstones
    assert "Beta.md" not in pipeline.index_state.note_hashes

    # Other notes still intact
    assert pipeline.graph_store.get_node("Alpha.md") is not None
    assert len(pipeline.vector_store.get_by_note_path("Alpha.md")) > 0


def test_pipeline_index_file_nonexistent_triggers_removal(
    pipeline: IndexingPipeline, test_vault: Path
) -> None:
    """Calling index_file on a non-existent file gracefully purges it and returns False."""
    pipeline.index_all(force=True)
    assert pipeline.graph_store.get_node("Beta.md") is not None

    (test_vault / "Beta.md").unlink()
    res = pipeline.index_file("Beta.md")
    assert res is False
    assert pipeline.graph_store.get_node("Beta.md") is None
    assert "Beta.md" in pipeline.index_state.tombstones


def test_pipeline_index_file_ignored_skipped(pipeline: IndexingPipeline) -> None:
    """Calling index_file on an ignored file or non-markdown file returns False."""
    assert pipeline.index_file(".obsidian/workspace.json") is False
    assert pipeline.index_file(".trash/Discarded.md") is False
    assert pipeline.index_file("diagram.png") is False


def test_pipeline_index_empty_markdown_file(pipeline: IndexingPipeline, test_vault: Path) -> None:
    """Verify indexing an empty markdown file creates a node and handles empty chunks safely."""
    empty_file = test_vault / "Empty.md"
    empty_file.write_text("", encoding="utf-8")

    res = pipeline.index_file("Empty.md")
    assert res is True

    node = pipeline.graph_store.get_node("Empty.md")
    assert node is not None
    assert node.title == "Empty"
    assert pipeline.vector_store.get_by_note_path("Empty.md") == []


# ---------------------------------------------------------------------------
# Debounce Queue Unit Tests
# ---------------------------------------------------------------------------


def test_debounce_queue_coalescing() -> None:
    """Verify rapid events within debounce_interval coalesce into exactly 1 execution."""
    executed_events: list[tuple[str, str]] = []

    def on_task(path: str, action: str) -> None:
        executed_events.append((path, action))

    queue = DebounceQueue(debounce_interval=0.15, callback=on_task)
    queue.start()

    try:
        # Rapidly push 5 consecutive modifications for note.md within 50ms
        for _ in range(5):
            queue.add("note.md", "index")
            time.sleep(0.01)

        # Before debounce window elapses, queue should hold 1 pending item and 0 executions
        assert queue.pending_count == 1
        assert len(executed_events) == 0

        # Wait for debounce window (0.15s) to elapse
        time.sleep(0.25)

        # Exactly ONE execution must occur!
        assert len(executed_events) == 1
        assert executed_events[0] == ("note.md", "index")
        assert queue.pending_count == 0

    finally:
        queue.stop(flush=False)


def test_debounce_queue_multiple_files_independent() -> None:
    """Verify different files are debounced and processed independently."""
    executed_events: list[tuple[str, str]] = []

    def on_task(path: str, action: str) -> None:
        executed_events.append((path, action))

    queue = DebounceQueue(debounce_interval=0.1, callback=on_task)
    queue.start()

    try:
        queue.add("note1.md", "index")
        queue.add("note2.md", "delete")

        time.sleep(0.2)

        paths = {e[0] for e in executed_events}
        assert paths == {"note1.md", "note2.md"}
        assert len(executed_events) == 2

    finally:
        queue.stop(flush=False)


def test_debounce_queue_flush() -> None:
    """Verify flush synchronously executes all pending items without waiting for timeout."""
    executed_events: list[tuple[str, str]] = []

    def on_task(path: str, action: str) -> None:
        executed_events.append((path, action))

    queue = DebounceQueue(debounce_interval=10.0, callback=on_task)  # Long debounce

    queue.add("file1.md", "index")
    queue.add("file2.md", "delete")
    assert queue.pending_count == 2
    assert len(executed_events) == 0

    queue.flush()
    assert queue.pending_count == 0
    assert len(executed_events) == 2


# ---------------------------------------------------------------------------
# Vault Watcher Event Handler Unit Tests
# ---------------------------------------------------------------------------


def test_vault_event_handler_dispatches_events(
    pipeline: IndexingPipeline, test_vault: Path
) -> None:
    """Verify VaultEventHandler correctly filters directories and forwards events to watcher."""
    handled_events: list[tuple[str, str]] = []
    watcher = VaultWatcher(vault_path=test_vault, pipeline=pipeline, debounce_interval=0.1)

    # Monkey-patch handle_event to inspect dispatch
    def mock_handle(full_path: str | Path, action: str) -> bool:
        handled_events.append((str(full_path), action))
        return True

    watcher.handle_event = mock_handle  # type: ignore[method-assign]
    handler = VaultEventHandler(watcher)

    # File created
    file_path = str(test_vault / "NewNote.md")
    handler.on_created(FileCreatedEvent(file_path))
    assert (file_path, "index") in handled_events

    # File modified
    handler.on_modified(FileModifiedEvent(file_path))
    assert (file_path, "index") in handled_events

    # File deleted
    handler.on_deleted(FileDeletedEvent(file_path))
    assert (file_path, "delete") in handled_events

    # File moved (both delete of old and index of new)
    dest_path = str(test_vault / "RenamedNote.md")
    handler.on_moved(FileMovedEvent(file_path, dest_path))
    assert (file_path, "delete") in handled_events
    assert (dest_path, "index") in handled_events

    # Directory modifications must be ignored
    dir_path = str(test_vault / "subfolder")
    handled_len = len(handled_events)
    handler.on_modified(DirModifiedEvent(dir_path))
    assert len(handled_events) == handled_len


# ---------------------------------------------------------------------------
# Vault Watcher Integration & Lifecycle Tests
# ---------------------------------------------------------------------------


def test_vault_watcher_lifecycle_controls(pipeline: IndexingPipeline, test_vault: Path) -> None:
    """Verify VaultWatcher start, stop, is_running, and context manager semantics."""
    watcher = VaultWatcher(vault_path=test_vault, pipeline=pipeline, debounce_interval=0.1)
    assert not watcher.is_running

    watcher.start()
    assert watcher.is_running

    # Idempotent start
    watcher.start()
    assert watcher.is_running

    watcher.stop()
    assert not watcher.is_running

    # Idempotent stop
    watcher.stop()
    assert not watcher.is_running

    # Context manager
    with VaultWatcher(vault_path=test_vault, pipeline=pipeline, debounce_interval=0.1) as w:
        assert w.is_running
    assert not w.is_running


@pytest.mark.asyncio
async def test_vault_watcher_async_lifecycle(pipeline: IndexingPipeline, test_vault: Path) -> None:
    """Verify asynchronous start, stop, and async context manager semantics."""
    watcher = VaultWatcher(vault_path=test_vault, pipeline=pipeline, debounce_interval=0.1)
    await watcher.astart()
    assert watcher.is_running
    await watcher.astop()
    assert not watcher.is_running

    async with VaultWatcher(
        vault_path=test_vault, pipeline=pipeline, debounce_interval=0.1
    ) as async_w:
        assert async_w.is_running
    assert not async_w.is_running


def test_vault_watcher_coalesces_500ms_rapid_modifications(
    pipeline: IndexingPipeline, test_vault: Path
) -> None:
    """Verify 500ms debounce window coalesces rapid consecutive edits into exactly 1 reindex."""
    reindexed_paths: list[str] = []

    def on_processed(path: str, action: str) -> None:
        reindexed_paths.append(path)

    # 500ms debounce matching specification
    watcher = VaultWatcher(
        vault_path=test_vault,
        pipeline=pipeline,
        debounce_interval=0.5,
        on_processed=on_processed,
    )
    watcher.queue.start()

    try:
        # Rapid consecutive triggers on Alpha.md within 500ms
        for _ in range(4):
            watcher.handle_event(test_vault / "Alpha.md", action="index")
            time.sleep(0.05)

        # Before 500ms elapses, no execution should have occurred
        assert len(reindexed_paths) == 0

        # Wait for debounce window (500ms + margin) to elapse
        time.sleep(0.65)

        # Exactly ONE reindex execution occurred
        assert len(reindexed_paths) == 1
        assert reindexed_paths[0] == "Alpha.md"

    finally:
        watcher.queue.stop(flush=False)


def test_vault_watcher_end_to_end_filesystem_integration(
    pipeline: IndexingPipeline, test_vault: Path
) -> None:
    """End-to-end test verifying Watchdog picks up disk file creation, edits, and deletions."""
    events_processed: list[tuple[str, str]] = []

    def on_processed(path: str, action: str) -> None:
        events_processed.append((path, action))

    # Fast 0.1s debounce for rapid test execution
    watcher = VaultWatcher(
        vault_path=test_vault,
        pipeline=pipeline,
        debounce_interval=0.1,
        on_processed=on_processed,
    )

    with watcher:
        # 1. Create a new markdown note on disk
        new_file = test_vault / "NewLiveNote.md"
        new_file.write_text(
            "---\ntitle: Live Note\ntags:\n  - live\n---\n# Live Note\nContent here.\n",
            encoding="utf-8",
        )

        # Give watchdog and debounce time to process
        time.sleep(0.4)

        assert pipeline.graph_store.get_node("NewLiveNote.md") is not None
        assert len(pipeline.vector_store.get_by_note_path("NewLiveNote.md")) > 0

        # 2. Modify the file on disk
        new_file.write_text(
            "---\ntitle: Live Note v2\ntags:\n  - live2\n---\n# Live Note v2\nUpdated.\n",
            encoding="utf-8",
        )
        time.sleep(0.4)

        node = pipeline.graph_store.get_node("NewLiveNote.md")
        assert node is not None
        assert node.title == "Live Note v2"

        # 3. Delete the file on disk
        new_file.unlink()
        time.sleep(0.4)

        assert pipeline.graph_store.get_node("NewLiveNote.md") is None
        assert len(pipeline.vector_store.get_by_note_path("NewLiveNote.md")) == 0
        assert "NewLiveNote.md" in pipeline.index_state.tombstones
