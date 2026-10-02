"""
Unit and integration tests for cold-start context summarizer and brief generator.

Verifies:
- Markdown brief formatting matching exact spec structure.
- Deduplication of read notes across different tool calls and path formats.
- Explicit detection and presentation of unmerged active branches.
- Strict token efficiency (< 500 tokens) even under heavy multi-agent activity.
- Temporal window filtering and max_events limiting.
- Agent and session scoping.
- Resilience against corrupted lines and rotated archive files.
"""

from __future__ import annotations

import gzip
from datetime import UTC, datetime, timedelta
from pathlib import Path

import git
import pytest

from synapse.ledger.session_log import LedgerEvent, LedgerManager
from synapse.ledger.summarizer import (
    ContextSummarizer,
    estimate_token_count,
    generate_context_brief,
    normalize_note_title,
)
from synapse.server import ServerContext
from synapse.write.git_manager import GitWorktreeManager


@pytest.fixture
def temp_ledger(tmp_path: Path) -> LedgerManager:
    """Fixture providing an isolated LedgerManager."""
    ledger_file = tmp_path / "ledger.jsonl"
    return LedgerManager(file_path=ledger_file)


@pytest.fixture
def git_vault(tmp_path: Path) -> tuple[Path, GitWorktreeManager]:
    """Fixture providing a initialized Git repository and GitWorktreeManager."""
    vault = tmp_path / "vault"
    vault.mkdir()
    repo = git.Repo.init(vault)
    (vault / "README.md").write_text("# Test Vault\n", encoding="utf-8")
    repo.git.add("README.md")
    repo.index.commit("Initial commit")

    mgr = GitWorktreeManager(vault_path=vault)
    return vault, mgr


class TestNormalizeNoteTitle:
    """Tests for note title normalization helper."""

    def test_strip_markdown_extensions(self) -> None:
        assert normalize_note_title("FAIN Literature Review.md") == "FAIN Literature Review"
        assert normalize_note_title("Notes/Draft.markdown") == "Draft"

    def test_strip_wikilinks(self) -> None:
        assert normalize_note_title("[[FAIN Literature Review]]") == "FAIN Literature Review"
        assert normalize_note_title("[[Literature/Deep Learning]]") == "Deep Learning"

    def test_strip_wikilink_alias(self) -> None:
        assert (
            normalize_note_title("[[Literature/FAIN Literature Review|Review]]")
            == "FAIN Literature Review"
        )

    def test_subfolder_paths(self) -> None:
        assert (
            normalize_note_title("Folder/Subfolder/Author Attribution Issues.md")
            == "Author Attribution Issues"
        )
        assert normalize_note_title("Relative/Path/Note") == "Note"


class TestEmptyLedgerBrief:
    """Tests for empty ledger and fallback brief generation."""

    def test_empty_ledger_brief_structure(self, temp_ledger: LedgerManager) -> None:
        brief = generate_context_brief(ledger=temp_ledger, window_hours=24)
        expected = (
            "### Synapse Context Brief (Last 24h)\n"
            "- **Active Branches:** None\n"
            "- **Recently Read Notes:** None\n"
            "- **Recent Staged Changes:** None"
        )
        assert brief == expected
        assert estimate_token_count(brief) < 50

    def test_nonexistent_ledger_path(self, tmp_path: Path) -> None:
        missing_file = tmp_path / "nonexistent" / "ledger.jsonl"
        brief = generate_context_brief(ledger=missing_file, window_hours=24)
        assert "- **Active Branches:** None" in brief
        assert "- **Recently Read Notes:** None" in brief
        assert "- **Recent Staged Changes:** None" in brief


class TestSpecExampleBrief:
    """Tests reproducing the exact scenario from the v0.4.1 specification."""

    def test_spec_exact_markdown_structure(self, temp_ledger: LedgerManager) -> None:
        now = datetime(2026, 6, 22, 15, 0, 0, tzinfo=UTC)

        # 1. capture_thought: Created 2026-06-22-1432-fain-citation-fix.md on session branch
        temp_ledger.record(
            agent_id="claude-code",
            session_id="sess_8f3a",
            tool_name="capture_thought",
            parameters={
                "title": "FAIN Citation Fix",
                "note_path": "2026-06-22-1432-fain-citation-fix.md",
                "branch": "agent/claude-code/sess_8f3a",
            },
            result_summary="Created 2026-06-22-1432-fain-citation-fix.md",
            timestamp="2026-06-22T14:32:00.000000Z",
        )

        # 2. get_note: [[Author Attribution Issues]]
        temp_ledger.record(
            agent_id="claude-code",
            session_id="sess_8f3a",
            tool_name="get_note",
            parameters={"note_path": "Author Attribution Issues.md"},
            result_summary="Read note: [[Author Attribution Issues]]",
            timestamp="2026-06-22T14:20:00.000000Z",
        )

        # 3. get_note: [[FAIN Literature Review]]
        temp_ledger.record(
            agent_id="claude-code",
            session_id="sess_8f3a",
            tool_name="get_note",
            parameters={"note_path": "Literature/FAIN Literature Review.md"},
            result_summary="Read note: [[FAIN Literature Review]]",
            timestamp="2026-06-22T14:10:00.000000Z",
        )

        brief = generate_context_brief(ledger=temp_ledger, window_hours=24, now=now)

        expected_lines = [
            "### Synapse Context Brief (Last 24h)",
            "- **Active Branches:** `agent/claude-code/sess_8f3a` (1 note staged)",
            (
                "- **Recently Read Notes:** `[[FAIN Literature Review]]`, "
                "`[[Author Attribution Issues]]`"
            ),
            "- **Recent Staged Changes:** Created `2026-06-22-1432-fain-citation-fix.md`",
        ]
        expected = "\n".join(expected_lines)
        assert brief == expected
        assert estimate_token_count(brief) < 100


class TestDeduplication:
    """Tests verifying deduplication of read notes across tools and paths."""

    def test_duplicate_reads_are_deduplicated(self, temp_ledger: LedgerManager) -> None:
        now = datetime.now(UTC)

        # Read Note A via get_note
        temp_ledger.record(
            agent_id="agent1",
            session_id="s1",
            tool_name="get_note",
            parameters={"note_path": "Literature/FAIN Literature Review.md"},
        )
        # Read Note A via search_vault
        temp_ledger.record(
            agent_id="agent1",
            session_id="s1",
            tool_name="search_vault",
            parameters={"query": "FAIN Literature Review"},
            result_summary="Found [[FAIN Literature Review]]",
        )
        # Read Note A via get_graph_context
        temp_ledger.record(
            agent_id="agent1",
            session_id="s1",
            tool_name="get_graph_context",
            parameters={"note_path": "FAIN Literature Review.md"},
        )
        # Read Note B
        temp_ledger.record(
            agent_id="agent1",
            session_id="s1",
            tool_name="get_note",
            parameters={"note_path": "Author Attribution Issues.md"},
        )
        # Read Note B again with brackets
        temp_ledger.record(
            agent_id="agent1",
            session_id="s1",
            tool_name="get_note",
            parameters={"note_path": "[[Author Attribution Issues]]"},
        )

        brief = generate_context_brief(ledger=temp_ledger, window_hours=24, now=now)

        # Note A should only appear once
        assert brief.count("[[FAIN Literature Review]]") == 1
        # Note B should only appear once
        assert brief.count("[[Author Attribution Issues]]") == 1
        assert (
            "- **Recently Read Notes:** `[[FAIN Literature Review]]`, "
            "`[[Author Attribution Issues]]`" in brief
        )


class TestStagedChanges:
    """Tests for capture_thought and propose_edit staged changes."""

    def test_created_and_edited_notes(self, temp_ledger: LedgerManager) -> None:
        now = datetime.now(UTC)

        # Creation
        temp_ledger.record(
            agent_id="agent-writer",
            session_id="sess-01",
            tool_name="capture_thought",
            parameters={"title": "New Idea", "note_path": "Notes/New-Idea.md"},
            result_summary="Created New-Idea.md",
        )

        # Edit
        temp_ledger.record(
            agent_id="agent-editor",
            session_id="sess-02",
            tool_name="propose_edit",
            parameters={"note_path": "Author Attribution Issues.md"},
            result_summary="Edited Author Attribution Issues.md",
        )

        brief = generate_context_brief(ledger=temp_ledger, window_hours=24, now=now)

        assert "Created `New-Idea.md`" in brief
        assert "Edited `Author Attribution Issues.md`" in brief
        assert (
            "- **Recent Staged Changes:** Created `New-Idea.md`, "
            "Edited `Author Attribution Issues.md`" in brief
        )

    def test_staged_changes_deduplication(self, temp_ledger: LedgerManager) -> None:
        now = datetime.now(UTC)

        # Note edited multiple times
        temp_ledger.record(
            agent_id="agent1",
            session_id="s1",
            tool_name="propose_edit",
            parameters={"note_path": "Doc.md"},
            result_summary="Edited Doc.md",
        )
        temp_ledger.record(
            agent_id="agent1",
            session_id="s1",
            tool_name="propose_edit",
            parameters={"note_path": "Doc.md"},
            result_summary="Edited Doc.md",
        )

        brief = generate_context_brief(ledger=temp_ledger, window_hours=24, now=now)
        assert brief.count("Doc.md") == 1


class TestActiveBranches:
    """Tests detecting unmerged active branches from ledger and git manager."""

    def test_active_branches_from_ledger_events(self, temp_ledger: LedgerManager) -> None:
        now = datetime.now(UTC)

        # Branch 1 with 1 note staged
        temp_ledger.record(
            agent_id="claude-code",
            session_id="sess_8f3a",
            tool_name="capture_thought",
            parameters={
                "title": "Fix",
                "note_path": "note1.md",
                "branch": "agent/claude-code/sess_8f3a",
            },
        )

        # Branch 2 with 2 notes staged
        temp_ledger.record(
            agent_id="researcher",
            session_id="sess_12",
            tool_name="capture_thought",
            parameters={
                "title": "Research 1",
                "note_path": "research1.md",
                "branch": "agent/researcher/sess_12",
            },
        )
        temp_ledger.record(
            agent_id="researcher",
            session_id="sess_12",
            tool_name="propose_edit",
            parameters={
                "note_path": "research2.md",
                "branch": "agent/researcher/sess_12",
            },
        )

        brief = generate_context_brief(ledger=temp_ledger, window_hours=24, now=now)
        assert "`agent/claude-code/sess_8f3a` (1 note staged)" in brief
        assert "`agent/researcher/sess_12` (2 notes staged)" in brief

    def test_active_branches_with_git_worktree_manager(
        self, temp_ledger: LedgerManager, git_vault: tuple[Path, GitWorktreeManager]
    ) -> None:
        vault, git_mgr = git_vault
        now = datetime.now(UTC)

        try:
            # Create a session branch and stage a note in the worktree
            branch_name = git_mgr.get_or_create_session_branch("agent1", "sess1")
            worktree_file = git_mgr.worktree_path / "NoteA.md"
            worktree_file.parent.mkdir(parents=True, exist_ok=True)
            worktree_file.write_text("# Note A Content\n", encoding="utf-8")

            git_mgr.stage_and_commit(
                agent_id="agent1",
                session_id="sess1",
                file_path="NoteA.md",
                message="Add Note A",
            )

            # Record event in ledger
            temp_ledger.record(
                agent_id="agent1",
                session_id="sess1",
                tool_name="capture_thought",
                parameters={"note_path": "NoteA.md", "branch": branch_name},
                result_summary="Created NoteA.md",
            )

            brief = generate_context_brief(
                ledger=temp_ledger,
                git_manager=git_mgr,
                window_hours=24,
                now=now,
            )

            assert f"`{branch_name}` (1 note staged)" in brief
        finally:
            git_mgr.close()


class TestFilteringAndLimiting:
    """Tests for window hours, max events, and agent/session filtering."""

    def test_window_hours_filtering(self, temp_ledger: LedgerManager) -> None:
        now = datetime(2026, 10, 2, 12, 0, 0, tzinfo=UTC)

        # Event within last 12h
        temp_ledger.record(
            agent_id="a1",
            session_id="s1",
            tool_name="get_note",
            parameters={"note_path": "RecentNote.md"},
            timestamp="2026-10-02T06:00:00.000000Z",
        )

        # Event 36h ago
        temp_ledger.record(
            agent_id="a1",
            session_id="s1",
            tool_name="get_note",
            parameters={"note_path": "OldNote.md"},
            timestamp="2026-09-30T18:00:00.000000Z",
        )

        # 24h window excludes OldNote
        brief_24 = generate_context_brief(ledger=temp_ledger, window_hours=24, now=now)
        assert "RecentNote" in brief_24
        assert "OldNote" not in brief_24
        assert "### Synapse Context Brief (Last 24h)" in brief_24

        # 48h window includes both
        brief_48 = generate_context_brief(ledger=temp_ledger, window_hours=48, now=now)
        assert "RecentNote" in brief_48
        assert "OldNote" in brief_48
        assert "### Synapse Context Brief (Last 48h)" in brief_48

    def test_unlimited_window_hours(self, temp_ledger: LedgerManager) -> None:
        temp_ledger.record(
            agent_id="a1",
            session_id="s1",
            tool_name="get_note",
            parameters={"note_path": "VeryOldNote.md"},
            timestamp="2020-01-01T00:00:00.000000Z",
        )
        brief = generate_context_brief(ledger=temp_ledger, window_hours=0)
        assert "### Synapse Context Brief\n" in brief
        assert "VeryOldNote" in brief

    def test_max_events_limiting(self, temp_ledger: LedgerManager) -> None:
        now = datetime.now(UTC)

        for i in range(20):
            ts = (now - timedelta(minutes=20 - i)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            temp_ledger.record(
                agent_id="a1",
                session_id="s1",
                tool_name="get_note",
                parameters={"note_path": f"Note_{i}.md"},
                timestamp=ts,
            )

        # Limit to 5 most recent events (Notes 15, 16, 17, 18, 19)
        brief = generate_context_brief(
            ledger=temp_ledger,
            window_hours=24,
            max_events=5,
            now=now,
        )
        assert "Note_19" in brief
        assert "Note_18" in brief
        assert "[[Note_0]]" not in brief
        assert "[[Note_1]]" not in brief

    def test_agent_and_session_id_filtering(self, temp_ledger: LedgerManager) -> None:
        now = datetime.now(UTC)

        temp_ledger.record(
            agent_id="agent-alpha",
            session_id="sess-A",
            tool_name="get_note",
            parameters={"note_path": "AlphaNote.md"},
        )
        temp_ledger.record(
            agent_id="agent-beta",
            session_id="sess-B",
            tool_name="get_note",
            parameters={"note_path": "BetaNote.md"},
        )

        brief_alpha = generate_context_brief(
            ledger=temp_ledger,
            agent_id="agent-alpha",
            window_hours=24,
            now=now,
        )
        assert "AlphaNote" in brief_alpha
        assert "BetaNote" not in brief_alpha

        brief_beta_sess = generate_context_brief(
            ledger=temp_ledger,
            session_id="sess-B",
            window_hours=24,
            now=now,
        )
        assert "BetaNote" in brief_beta_sess
        assert "AlphaNote" not in brief_beta_sess


class TestTokenEfficiencyUnderHeavyLoad:
    """Tests verifying strict < 500 token budget under extreme load."""

    def test_token_budget_strictly_under_500(self, temp_ledger: LedgerManager) -> None:
        now = datetime.now(UTC)

        # Simulate heavy multi-agent activity: 50 read events across unique notes
        for i in range(50):
            temp_ledger.record(
                agent_id=f"agent-{i % 5}",
                session_id=f"sess-{i % 10}",
                tool_name="get_note",
                parameters={"note_path": f"Deep_Topic_Explanation_Volume_{i}.md"},
            )

        # 30 staged capture thoughts across 15 branches
        for i in range(30):
            temp_ledger.record(
                agent_id=f"agent-{i % 15}",
                session_id=f"sess-{i % 15}",
                tool_name="capture_thought",
                parameters={
                    "title": f"Comprehensive Literature Review Chapter {i}",
                    "note_path": f"2026-06-22-1432-chapter-{i}.md",
                    "branch": f"agent/agent-{i % 15}/sess-{i % 15}",
                },
                result_summary=f"Created 2026-06-22-1432-chapter-{i}.md",
            )

        brief = generate_context_brief(
            ledger=temp_ledger,
            window_hours=24,
            max_events=100,
            now=now,
        )

        tokens = estimate_token_count(brief)
        # Verify strictly bounded under 500 tokens
        assert tokens < 500, f"Context brief exceeded token budget: {tokens} tokens"
        assert "(+" in brief  # Truncation marker was applied


class TestResilienceAndEdgeCases:
    """Tests checking corrupted lines, archives, and ServerContext integration."""

    def test_corrupted_lines_in_ledger_file(self, tmp_path: Path) -> None:
        ledger_path = tmp_path / "ledger.jsonl"
        valid_event = LedgerEvent(
            agent_id="test",
            session_id="s1",
            tool_name="get_note",
            parameters={"note_path": "ValidNote.md"},
        )
        content = (
            "NOT VALID JSON\n"
            + valid_event.model_dump_json()
            + "\n"
            + '{"corrupted": true}\n'
            + "   \n"
        )
        ledger_path.write_text(content, encoding="utf-8")

        brief = generate_context_brief(ledger=ledger_path, window_hours=24)
        assert "ValidNote" in brief
        assert "- **Recently Read Notes:** `[[ValidNote]]`" in brief

    def test_archived_files_included(self, tmp_path: Path) -> None:
        now = datetime.now(UTC)
        archived_gz = tmp_path / "ledger-20261001-120000.jsonl.gz"

        archived_event = LedgerEvent(
            agent_id="old-agent",
            session_id="old-sess",
            tool_name="get_note",
            parameters={"note_path": "ArchivedNote.md"},
            timestamp=(now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        )
        with gzip.open(archived_gz, "wt", encoding="utf-8") as f:
            f.write(archived_event.model_dump_json() + "\n")

        active_file = tmp_path / "ledger.jsonl"
        active_event = LedgerEvent(
            agent_id="new-agent",
            session_id="new-sess",
            tool_name="get_note",
            parameters={"note_path": "ActiveNote.md"},
            timestamp=now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        )
        active_file.write_text(active_event.model_dump_json() + "\n", encoding="utf-8")

        brief = generate_context_brief(ledger=active_file, window_hours=24, now=now)
        assert "ActiveNote" in brief
        assert "ArchivedNote" in brief

    def test_server_context_integration(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        db_dir = tmp_path / "db"
        db_dir.mkdir()

        ledger_file = db_dir / "ledger.jsonl"
        ledger = LedgerManager(file_path=ledger_file)
        ledger.record(
            agent_id="agent1",
            session_id="s1",
            tool_name="get_note",
            parameters={"note_path": "ServerContextNote.md"},
        )

        ctx = ServerContext(
            vault_path=vault,
            database_dir=db_dir,
            ledger=ledger,
        )

        brief = ctx.get_context_brief(window_hours=24)
        assert "ServerContextNote" in brief

    def test_context_summarizer_class_instance(self, temp_ledger: LedgerManager) -> None:
        temp_ledger.record(
            agent_id="test-agent",
            session_id="test-sess",
            tool_name="get_note",
            parameters={"note_path": "ClassTestNote.md"},
        )
        summarizer = ContextSummarizer(ledger=temp_ledger)
        brief = summarizer.generate_brief(window_hours=24)
        assert "ClassTestNote" in brief
        assert "- **Recently Read Notes:** `[[ClassTestNote]]`" in brief
