"""
Unit and integration tests for unified CLI command suite.

Verifies:
  - Subcommand parsing and help text for serve, ui, review, reindex, decay, purge, ledger prune.
  - synapse purge cleans cache files without deleting vault markdown files.
  - synapse decay prints formatted terminal summary of vault health.
  - synapse ledger prune cleans up historical ledger records per retention spec.
  - synapse review terminal diff inspection and interactive/batch merge/reject.
  - synapse reindex forces complete vault reindex into vector and graph stores.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import git
import pytest

from synapse.cli import (
    build_parser,
    main,
    parse_args,
    purge_cache,
    render_terminal_diff,
    run_decay,
    run_ledger_prune,
    run_purge,
    run_reindex,
    run_review,
)
from synapse.indexer.embedder import LocalEmbedder
from synapse.ledger.session_log import (
    LedgerEvent,
    LedgerManager,
    parse_retention_window,
)
from synapse.server import ServerContext


def deterministic_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic embedding generator producing 384-dimensional vectors for fast testing."""
    return [[0.05] * 384 for _ in texts]


@pytest.fixture
def mock_embedder() -> LocalEmbedder:
    """Fixture providing a mock embedder with zero network overhead."""
    return LocalEmbedder(embed_fn=deterministic_embed_fn)


@pytest.fixture
def test_git_vault(tmp_path: Path) -> Path:
    """Fixture creating a sample Obsidian vault initialized as a Git repository."""
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)

    repo = git.Repo.init(str(vault))
    # Configure actor
    with repo.config_writer() as config:
        config.set_value("user", "name", "Synapse Human")
        config.set_value("user", "email", "human@synapse.local")

    # Initial note on main branch
    note1 = vault / "Index.md"
    note1.write_text(
        "---\ntitle: Index\nstatus: reviewed\ntags:\n  - project/core\n---\n"
        "# Index Note\n\nWelcome to [[Architecture]].\n",
        encoding="utf-8",
    )
    repo.index.add(["Index.md"])
    repo.index.commit("Initial commit on main")

    # Rename or ensure branch is main
    try:
        repo.git.branch("-M", "main")
    except Exception:
        pass

    return vault


# =========================================================================
# 1. Argument Parsing & Help Text Tests
# =========================================================================


def test_cli_help_displays_all_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    """Definition of Done: synapse --help displays all subcommands with concise descriptions."""
    parser = build_parser()
    help_text = parser.format_help()

    assert "serve" in help_text
    assert "ui" in help_text
    assert "review" in help_text
    assert "reindex" in help_text
    assert "decay" in help_text
    assert "purge" in help_text
    assert "ledger" in help_text


def test_cli_default_command_to_serve() -> None:
    """Invoking synapse with no args or options defaults to 'serve' subcommand."""
    args_empty = parse_args([])
    assert args_empty.command == "serve"
    assert args_empty.transport == "stdio"

    args_opt = parse_args(["--transport", "sse", "--port", "9123"])
    assert args_opt.command == "serve"
    assert args_opt.transport == "sse"
    assert args_opt.port == 9123


def test_cli_parse_serve_subcommand() -> None:
    """Parse serve subcommand with various transport, network, and watch options."""
    args = parse_args(
        [
            "serve",
            "--transport",
            "sse",
            "--host",
            "0.0.0.0",
            "--port",
            "8888",
            "--no-watch",
            "--reindex",
            "--log-level",
            "DEBUG",
        ]
    )
    assert args.command == "serve"
    assert args.transport == "sse"
    assert args.host == "0.0.0.0"
    assert args.port == 8888
    assert args.watch is False
    assert args.reindex is True
    assert args.log_level == "DEBUG"


def test_cli_parse_ui_subcommand() -> None:
    """Parse ui subcommand options."""
    args = parse_args(
        [
            "ui",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--no-open",
            "--watch",
        ]
    )
    assert args.command == "ui"
    assert args.host == "127.0.0.1"
    assert args.port == 8765
    assert args.open_browser is False
    assert args.watch is True


def test_cli_parse_review_subcommand() -> None:
    """Parse review subcommand options including branch, format, and batch flags."""
    args = parse_args(
        [
            "review",
            "--branch",
            "agent/claude/sess-99",
            "--format",
            "unified",
            "--merge-all",
            "--non-interactive",
        ]
    )
    assert args.command == "review"
    assert args.branch == "agent/claude/sess-99"
    assert args.format == "unified"
    assert args.merge_all is True
    assert args.non_interactive is True


def test_cli_parse_reindex_subcommand() -> None:
    """Parse reindex subcommand options."""
    args = parse_args(["reindex", "--vault-path", "/my/vault", "--quiet"])
    assert args.command == "reindex"
    assert args.vault_path == "/my/vault"
    assert args.quiet is True


def test_cli_parse_decay_subcommand() -> None:
    """Parse decay subcommand options."""
    args = parse_args(
        [
            "decay",
            "--stale-draft-days",
            "21",
            "--abandoned-branch-days",
            "14",
            "--similarity-threshold",
            "0.92",
            "--format",
            "json",
            "-o",
            "/tmp/report.json",
        ]
    )
    assert args.command == "decay"
    assert args.stale_draft_days == 21
    assert args.abandoned_branch_days == 14
    assert args.similarity_threshold == 0.92
    assert args.format == "json"
    assert args.output == "/tmp/report.json"


def test_cli_parse_purge_subcommand() -> None:
    """Parse purge subcommand options."""
    args = parse_args(
        [
            "purge",
            "--database-dir",
            "/tmp/.synapse",
            "--force",
            "--include-ledger",
        ]
    )
    assert args.command == "purge"
    assert args.database_dir == "/tmp/.synapse"
    assert args.force is True
    assert args.include_ledger is True


def test_cli_parse_ledger_prune_subcommand() -> None:
    """Parse ledger prune subcommand options."""
    args = parse_args(
        [
            "ledger",
            "prune",
            "--older-than",
            "14d",
            "--dry-run",
            "--force",
        ]
    )
    assert args.command == "ledger"
    assert args.ledger_command == "prune"
    assert args.older_than == "14d"
    assert args.dry_run is True
    assert args.force is True


def test_cli_parse_retention_window_helper() -> None:
    """Verify parse_retention_window helper handles various formats and units."""
    assert parse_retention_window("30d") == timedelta(days=30)
    assert parse_retention_window("7days") == timedelta(days=7)
    assert parse_retention_window("2w") == timedelta(weeks=2)
    assert parse_retention_window("24h") == timedelta(hours=24)
    assert parse_retention_window("60m") == timedelta(minutes=60)
    assert parse_retention_window("30") == timedelta(days=30)
    assert parse_retention_window(15) == timedelta(days=15)
    assert parse_retention_window(timedelta(days=5)) == timedelta(days=5)

    with pytest.raises(ValueError, match="Invalid retention window"):
        parse_retention_window("invalid")


# =========================================================================
# 2. synapse purge Tests (Definition of Done: cleans cache without deleting markdown)
# =========================================================================


def test_purge_cleans_cache_without_deleting_vault_markdown(tmp_path: Path) -> None:
    """
    Definition of Done: synapse purge successfully cleans cache files without
    deleting vault markdown files.
    """
    vault = tmp_path / "vault"
    vault.mkdir()
    note_a = vault / "NoteA.md"
    note_a.write_text("# Note A\nImportant content\n", encoding="utf-8")
    note_b = vault / "Subfolder" / "NoteB.markdown"
    note_b.parent.mkdir()
    note_b.write_text("# Note B\nSubfolder content\n", encoding="utf-8")

    db_dir = tmp_path / "synapse_db"
    db_dir.mkdir()

    # Create dummy LanceDB and SQLite cache files
    lance_dir = db_dir / "lancedb" / "data.lance"
    lance_dir.mkdir(parents=True, exist_ok=True)
    (lance_dir / "table.lance").write_text("lance vector data", encoding="utf-8")

    graph_db = db_dir / "graph.db"
    graph_db.write_text("sqlite data", encoding="utf-8")
    graph_wal = db_dir / "graph.db-wal"
    graph_wal.write_text("wal data", encoding="utf-8")
    state_json = db_dir / "pipeline_state.json"
    state_json.write_text("{}", encoding="utf-8")
    log_file = db_dir / "synapse.log"
    log_file.write_text("log data", encoding="utf-8")
    ledger_file = db_dir / "ledger.jsonl"
    ledger_file.write_text('{"event": 1}\n', encoding="utf-8")

    # Vault shadow worktree
    v_synapse = vault / ".synapse" / "worktree"
    v_synapse.mkdir(parents=True)
    (v_synapse / "shadow.txt").write_text("shadow data", encoding="utf-8")

    # Run purge without ledger
    stats = purge_cache(database_dir=db_dir, vault_path=vault, include_ledger=False)

    assert stats["vault_markdown_untouched"] is True
    # LanceDB directory removed
    assert not (db_dir / "lancedb").exists()
    # SQLite graph files removed
    assert not graph_db.exists()
    assert not graph_wal.exists()
    assert not state_json.exists()
    assert not log_file.exists()
    # Shadow worktree removed
    assert not (vault / ".synapse" / "worktree").exists()

    # Ledger preserved when include_ledger is False
    assert ledger_file.exists()

    # CRITICAL: Vault markdown notes must be 100% untouched
    assert note_a.exists()
    assert note_a.read_text(encoding="utf-8") == "# Note A\nImportant content\n"
    assert note_b.exists()
    assert note_b.read_text(encoding="utf-8") == "# Note B\nSubfolder content\n"


def test_purge_cli_execution_with_all_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify synapse purge CLI command runs with --all and --force."""
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    (db_dir / "graph.db").write_text("sqlite", encoding="utf-8")
    (db_dir / "ledger.jsonl").write_text("ledger", encoding="utf-8")

    res = run_purge(database_dir=db_dir, include_ledger=True, force=True)
    assert res == 0

    out = capsys.readouterr().out
    assert "✓ Purge complete" in out
    assert "Vault markdown files remained completely untouched." in out
    assert not (db_dir / "graph.db").exists()
    assert not (db_dir / "ledger.jsonl").exists()


def test_purge_cli_aborted_by_user(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify purge aborts when user answers 'n' to confirmation prompt."""
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    (db_dir / "graph.db").write_text("sqlite", encoding="utf-8")

    res = run_purge(database_dir=db_dir, force=False, input_fn=lambda _: "n")
    assert res == 0

    out = capsys.readouterr().out
    assert "Purge aborted." in out
    # File was not deleted
    assert (db_dir / "graph.db").exists()


# =========================================================================
# 3. synapse decay Tests (Definition of Done: formatted terminal summary)
# =========================================================================


def test_decay_cli_terminal_summary_output(
    test_git_vault: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mock_embedder: LocalEmbedder,
) -> None:
    """
    Definition of Done: synapse decay prints formatted terminal summary of vault health.
    """
    # Create a draft note with past mtime to trigger stale draft
    draft = test_git_vault / "StaleDraft.md"
    draft.write_text(
        "---\ntitle: Stale Draft Note\nstatus: draft\ntags:\n  - idea\n---\n"
        "# Stale Draft\n\nPoints to [[NonExistentTarget]].\n",
        encoding="utf-8",
    )
    # Set mtime back 20 days
    past_ts = (datetime.now(UTC) - timedelta(days=20)).timestamp()
    import os

    os.utime(draft, (past_ts, past_ts))

    db_dir = tmp_path / "decay_db"

    # Index into stores
    ctx = ServerContext(vault_path=test_git_vault, database_dir=db_dir, embedder=mock_embedder)
    ctx.initialize(force_reindex=True, start_watcher=False)
    ctx.shutdown()

    # Run decay CLI command
    res = run_decay(
        vault_path=test_git_vault,
        database_dir=db_dir,
        stale_draft_days=14,
        output_format="markdown",
    )
    assert res == 0

    captured = capsys.readouterr()
    report_text = captured.out

    assert "# Synapse Vault Decay Audit Report" in report_text
    assert "Stale Unreviewed Drafts" in report_text
    assert "StaleDraft.md" in report_text
    assert "Dangling Wikilinks" in report_text
    assert "NonExistentTarget" in report_text


def test_decay_cli_json_and_output_file(
    test_git_vault: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify decay CLI supports JSON output and writing to --output file."""
    db_dir = tmp_path / "decay_db"
    out_file = tmp_path / "decay_report.json"

    res = run_decay(
        vault_path=test_git_vault,
        database_dir=db_dir,
        output_format="json",
        output_file=out_file,
    )
    assert res == 0

    assert out_file.exists()
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert "vault_path" in payload
    assert "stale_drafts" in payload
    assert "dangling_links" in payload

    captured = capsys.readouterr()
    assert "Decay report saved to:" in captured.out


# =========================================================================
# 4. synapse ledger prune Tests (Definition of Done: cleans historical records)
# =========================================================================


def test_ledger_prune_cleans_historical_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Definition of Done: synapse ledger prune cleans up historical ledger records
    per retention spec.
    """
    db_dir = tmp_path / "ledger_db"
    db_dir.mkdir()
    ledger_path = db_dir / "ledger.jsonl"
    manager = LedgerManager(file_path=ledger_path)

    now = datetime(2026, 10, 3, 12, 0, 0, tzinfo=UTC)

    # 1. Old events (> 30 days old)
    old_time = now - timedelta(days=45)
    for i in range(5):
        ev = LedgerEvent(
            timestamp=old_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            agent_id="claude",
            session_id="sess-old",
            tool_name="search_vault",
            parameters={"query": f"old-{i}"},
        )
        manager.append(ev)

    # Rotate old events into an archive
    archive_path = manager.rotate(timestamp="20260815-000000")
    assert archive_path is not None
    assert archive_path.exists()

    # 2. Recent events (< 30 days old)
    recent_time = now - timedelta(days=5)
    for i in range(3):
        ev = LedgerEvent(
            timestamp=recent_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            agent_id="claude",
            session_id="sess-recent",
            tool_name="capture_thought",
            parameters={"thought": f"recent-{i}"},
        )
        manager.append(ev)

    # Execute dry-run prune
    stats_dry = manager.prune(older_than="30d", dry_run=True, now=now)
    assert stats_dry["events_pruned"] == 5
    assert stats_dry["events_retained"] == 3
    assert stats_dry["files_removed"] == 1
    # Archive file should still exist after dry run
    assert archive_path.exists()

    # Execute real prune via run_ledger_prune
    res = run_ledger_prune(
        older_than="30d",
        database_dir=db_dir,
        dry_run=False,
        force=True,
    )
    assert res == 0

    out = capsys.readouterr().out
    assert "✓ Pruned" in out
    assert "30d" in out

    # The archive containing only 45-day-old events must be removed
    assert not archive_path.exists()

    # Active ledger still contains the 3 recent events
    active_events = manager.get_events()
    assert len(active_events) == 3


def test_ledger_prune_partial_archive_retention(tmp_path: Path) -> None:
    """Verify archive containing both old and new events is rewritten compressed."""
    db_dir = tmp_path / "mixed_db"
    db_dir.mkdir()
    ledger_file = db_dir / "ledger.jsonl"
    manager = LedgerManager(file_path=ledger_file)

    now = datetime(2026, 10, 3, 12, 0, 0, tzinfo=UTC)
    old_time = now - timedelta(days=40)
    new_time = now - timedelta(days=2)

    # Write mixed events into active log then rotate
    ev1 = LedgerEvent(
        timestamp=old_time.isoformat(), agent_id="a1", session_id="s1", tool_name="t1"
    )
    ev2 = LedgerEvent(
        timestamp=new_time.isoformat(), agent_id="a2", session_id="s2", tool_name="t2"
    )
    manager.append(ev1)
    manager.append(ev2)
    arch = manager.rotate()
    assert arch is not None

    stats = manager.prune(older_than="30d", dry_run=False, now=now)
    assert stats["events_pruned"] == 1
    assert stats["events_retained"] == 1
    assert stats["archives_updated"] == 1
    # Archive still exists but now contains only ev2
    assert arch.exists()
    arch_events = manager._read_file_events(arch)
    assert len(arch_events) == 1
    assert arch_events[0].session_id == "s2"


# =========================================================================
# 5. synapse reindex Tests
# =========================================================================


def test_reindex_cli_execution(
    test_git_vault: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mock_embedder: LocalEmbedder,
) -> None:
    """Verify synapse reindex command rebuilds vector and graph indexes."""
    db_dir = tmp_path / "reindex_db"

    # Add a second note
    (test_git_vault / "Beta.md").write_text(
        "# Beta Note\nConnected to [[Index]].\n", encoding="utf-8"
    )

    res = run_reindex(
        vault_path=test_git_vault,
        database_dir=db_dir,
        quiet=False,
        embedder=mock_embedder,
    )
    assert res == 0

    out = capsys.readouterr().out
    assert "✓ Vault reindexed successfully" in out

    # Verify store contents
    ctx = ServerContext(vault_path=test_git_vault, database_dir=db_dir, embedder=mock_embedder)
    assert ctx.vector_store.count() > 0
    assert ctx.graph_store.count_nodes() >= 2
    ctx.shutdown()


# =========================================================================
# 6. synapse review Tests (Terminal Diff Inspection & Merges)
# =========================================================================


def test_review_no_pending_branches(
    test_git_vault: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify review reports 'Vault is in sync' when no pending branches exist."""
    db_dir = tmp_path / "review_db"
    res = run_review(vault_path=test_git_vault, database_dir=db_dir)
    assert res == 0
    assert "No pending branches to review. Vault is in sync." in capsys.readouterr().out


def test_review_branch_not_found(
    test_git_vault: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify review reports missing branch error when specific branch is requested."""
    db_dir = tmp_path / "review_db"
    res = run_review(vault_path=test_git_vault, database_dir=db_dir, branch="non-existent")
    assert res == 1
    assert "not found in pending review queue" in capsys.readouterr().out


def test_review_interactive_merge(
    test_git_vault: Path, tmp_path: Path, mock_embedder: LocalEmbedder
) -> None:
    """Verify interactive review merges branch into main when user chooses 'a'."""
    db_dir = tmp_path / "review_db"
    ctx = ServerContext(vault_path=test_git_vault, database_dir=db_dir, embedder=mock_embedder)
    git_mgr = ctx.get_git_manager()

    # Create agent branch in worktree
    branch_name = git_mgr.get_or_create_session_branch("claude", "sess-test")
    assert "agent/claude" in branch_name
    wt_note = git_mgr.worktree_path / "Index.md"
    wt_note.write_text(
        "---\ntitle: Index\nstatus: reviewed\ntags:\n  - project/core\n---\n"
        "# Index Note\n\nModified in session by Claude.\n\n## Why (agent's reasoning)\n"
        "Testing terminal review fast-forward merge.\n",
        encoding="utf-8",
    )
    git_mgr.stage_and_commit(
        agent_id="claude",
        session_id="sess-test",
        file_path="Index.md",
        message="Update Index note",
    )

    # Simulate answering 'a' (accept)
    res = run_review(
        context=ctx,
        input_fn=lambda _: "a",
    )
    assert res == 0

    # Verify that vault main branch received the update
    main_content = (test_git_vault / "Index.md").read_text(encoding="utf-8")
    assert "Modified in session by Claude" in main_content

    # Verify ledger recorded the merge
    events = [e for e in ctx.ledger.get_events() if e.tool_name == "merge_branch"]
    assert len(events) >= 1
    ctx.shutdown()


def test_review_interactive_reject(
    test_git_vault: Path, tmp_path: Path, mock_embedder: LocalEmbedder
) -> None:
    """Verify interactive review rejects and deletes branch when user chooses 'r'."""
    db_dir = tmp_path / "review_db"
    ctx = ServerContext(vault_path=test_git_vault, database_dir=db_dir, embedder=mock_embedder)
    git_mgr = ctx.get_git_manager()

    branch_name = git_mgr.get_or_create_session_branch("codex", "sess-reject")
    wt_note = git_mgr.worktree_path / "BadNote.md"
    wt_note.write_text("# Bad Note\nReject me\n", encoding="utf-8")
    git_mgr.stage_and_commit(
        agent_id="codex",
        session_id="sess-reject",
        file_path="BadNote.md",
        message="Add bad note",
    )

    # Simulate answering 'r' (reject) and 'y' (confirm)
    inputs = iter(["r", "y"])
    res = run_review(
        context=ctx,
        input_fn=lambda _: next(inputs),
    )
    assert res == 0

    # Branch must be deleted
    heads = [h.name for h in git_mgr.primary_repo.heads]
    assert branch_name not in heads

    # Verify ledger recorded rejection
    events = [e for e in ctx.ledger.get_events() if e.tool_name == "reject_branch"]
    assert len(events) >= 1
    ctx.shutdown()


def test_review_batch_merge_all(
    test_git_vault: Path, tmp_path: Path, mock_embedder: LocalEmbedder
) -> None:
    """Verify --merge-all merges all clean pending branches without prompt."""
    db_dir = tmp_path / "review_db"
    ctx = ServerContext(vault_path=test_git_vault, database_dir=db_dir, embedder=mock_embedder)
    git_mgr = ctx.get_git_manager()

    git_mgr.get_or_create_session_branch("agent1", "sess-1")
    (git_mgr.worktree_path / "Batch1.md").write_text("# Batch 1\n", encoding="utf-8")
    git_mgr.stage_and_commit("agent1", "sess-1", "Batch1.md", "Batch commit 1")

    res = run_review(context=ctx, merge_all=True)
    assert res == 0

    assert (test_git_vault / "Batch1.md").exists()
    ctx.shutdown()


def test_render_terminal_diff_both_formats(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify render_terminal_diff outputs without error for side-by-side and unified."""
    diff_sample = {
        "branch": "agent/test/s1",
        "reasoning": "Adding new section for testing.",
        "diff": (
            "--- a/test.md\n+++ b/test.md\n@@ -1,2 +1,3 @@\n line1\n-line2\n+line2_mod\n+line3\n"
        ),
        "hunks": [
            {
                "old_start": 1,
                "old_count": 2,
                "new_start": 1,
                "new_count": 3,
                "header": "@@ -1,2 +1,3 @@",
                "lines": [
                    {"op": " ", "text": "line1"},
                    {"op": "-", "text": "line2"},
                    {"op": "+", "text": "line2_mod"},
                    {"op": "+", "text": "line3"},
                ],
            }
        ],
        "files": [
            {
                "path": "test.md",
                "hunks": [
                    {
                        "old_start": 1,
                        "old_count": 2,
                        "new_start": 1,
                        "new_count": 3,
                        "header": "@@ -1,2 +1,3 @@",
                        "lines": [
                            {"op": " ", "text": "line1"},
                            {"op": "-", "text": "line2"},
                            {"op": "+", "text": "line2_mod"},
                            {"op": "+", "text": "line3"},
                        ],
                    }
                ],
            }
        ],
    }

    # Should not raise exception
    render_terminal_diff(diff_sample, format_type="side-by-side")
    render_terminal_diff(diff_sample, format_type="unified")


# =========================================================================
# 7. Main Entrypoint Dispatcher Tests
# =========================================================================


def test_main_dispatcher_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify main() routes subcommands to respective handler functions."""
    called: dict[str, bool] = {}

    monkeypatch.setattr(
        "synapse.cli.run_reindex", lambda **kw: called.setdefault("reindex", True) and 0
    )
    monkeypatch.setattr(
        "synapse.cli.run_purge", lambda **kw: called.setdefault("purge", True) and 0
    )
    monkeypatch.setattr(
        "synapse.cli.run_decay", lambda **kw: called.setdefault("decay", True) and 0
    )
    monkeypatch.setattr(
        "synapse.cli.run_review", lambda **kw: called.setdefault("review", True) and 0
    )
    monkeypatch.setattr(
        "synapse.cli.run_ledger_prune", lambda **kw: called.setdefault("ledger_prune", True) and 0
    )

    assert main(["reindex"]) == 0
    assert called.get("reindex") is True

    assert main(["purge", "--force"]) == 0
    assert called.get("purge") is True

    assert main(["decay"]) == 0
    assert called.get("decay") is True

    assert main(["review", "--non-interactive"]) == 0
    assert called.get("review") is True

    assert main(["ledger", "prune", "--older-than", "7d"]) == 0
    assert called.get("ledger_prune") is True
