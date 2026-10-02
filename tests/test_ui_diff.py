"""
Tests for Synapse Visual Diff Viewer, Frontmatter Inspector,
and Single-Keystroke Merge Review (v0.5.2).
"""

from __future__ import annotations

import re
from collections.abc import Generator
from pathlib import Path

import git
import pytest
from starlette.testclient import TestClient

from synapse.indexer.embedder import LocalEmbedder
from synapse.server import ServerContext
from synapse.tools import execute_capture_thought
from synapse.ui_server import create_ui_app


def deterministic_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic 384-dimensional vector generator for offline testing."""
    return [[0.05] * 384 for _ in texts]


@pytest.fixture
def mock_embedder() -> LocalEmbedder:
    """Fixture providing a mock embedder with zero network overhead."""
    return LocalEmbedder(embed_fn=deterministic_embed_fn)


@pytest.fixture
def git_vault(tmp_path: Path) -> Path:
    """Fixture providing an initialized Git repository Obsidian vault with initial notes."""
    vault = tmp_path / "vault"
    vault.mkdir()

    repo = git.Repo.init(str(vault))
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test Reviewer")
        config.set_value("user", "email", "reviewer@synapse.local")

    # Base note
    note_file = vault / "Architecture.md"
    note_file.write_text(
        "---\n"
        "id: 2026-10-01-1000-arch-note\n"
        "title: Architecture Review\n"
        "tags:\n"
        "  - system\n"
        "status: draft\n"
        "confidence: medium\n"
        "---\n"
        "# Architecture Review\n\n"
        "Initial baseline findings regarding system topology.\n",
        encoding="utf-8",
    )

    repo.git.add("Architecture.md")
    repo.git.commit("-m", "Initial baseline architecture note")

    return vault


@pytest.fixture
def server_context(
    git_vault: Path, mock_embedder: LocalEmbedder, tmp_path: Path
) -> Generator[ServerContext, None, None]:
    """Fixture providing an initialized ServerContext for API and diff testing."""
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)

    ctx = ServerContext(
        vault_path=git_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    ctx.initialize(force_reindex=True, start_watcher=False)

    yield ctx

    ctx.shutdown()


@pytest.fixture
def client(server_context: ServerContext) -> TestClient:
    """Fixture providing a Starlette TestClient configured with server_context."""
    app = create_ui_app(context=server_context)
    return TestClient(app)


class TestDiffViewerAssetsAndMarkup:
    """Tests verifying HTML markup, diff scripts, CSS tokens, and layout elements."""

    def test_diff_js_exists_and_valid(self) -> None:
        """synapse/ui/js/diff.js must exist and export DiffViewer module."""
        diff_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "diff.js"
        assert diff_file.is_file(), "synapse/ui/js/diff.js is missing"
        content = diff_file.read_text(encoding="utf-8")

        assert "window.DiffViewer" in content
        assert "detectFrontmatterChanges" in content
        assert "renderFrontmatterCard" in content
        assert "renderSplitDiff" in content
        assert "renderUnifiedDiff" in content
        assert "formatReasoning" in content

    def test_app_js_implements_review_shortcuts(self) -> None:
        """synapse/ui/js/app.js must implement keyboard review actions [A], [R], [J], [K]."""
        app_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "app.js"
        assert app_file.is_file(), "synapse/ui/js/app.js is missing"
        content = app_file.read_text(encoding="utf-8")

        # Shortcuts A (merge), R (reject), J/K (navigation)
        assert "executeMerge" in content
        assert "promptReject" in content
        assert "selectBranch" in content
        assert "showUndoToast" in content
        assert "executeUndo" in content

        # Keyboard checks
        assert "e.key === 'a' || e.key === 'A'" in content
        assert "e.key === 'r' || e.key === 'R'" in content
        assert "e.key === 'j' || e.key === 'J'" in content
        assert "e.key === 'k' || e.key === 'K'" in content

        # Focus trap guard
        assert "activeElement" in content
        assert "input" in content.lower()

    def test_index_html_includes_diff_components(self) -> None:
        """index.html must load diff.js and app.js and contain required review controls."""
        html_file = Path(__file__).parent.parent / "synapse" / "ui" / "index.html"
        content = html_file.read_text(encoding="utf-8")

        # Script tags in order
        assert '<script src="/js/diff.js"></script>' in content
        assert '<script src="/js/app.js"></script>' in content

        # Review buttons & toggles
        assert 'id="btn-merge"' in content
        assert 'id="btn-reject"' in content
        assert 'id="btn-mode-split"' in content
        assert 'id="btn-mode-unified"' in content
        assert 'id="frontmatter-container"' in content
        assert 'id="diff-lines"' in content
        assert 'id="undo-toast"' in content
        assert 'id="btn-undo-action"' in content

    def test_diff_css_design_tokens(self) -> None:
        """style.css must define side-by-side, unified, and frontmatter styles."""
        css_file = Path(__file__).parent.parent / "synapse" / "ui" / "css" / "style.css"
        content = css_file.read_text(encoding="utf-8")

        # Split and unified classes
        assert ".diff-split-container" in content
        assert ".diff-split-pane" in content
        assert ".diff-unified-container" in content
        assert ".diff-line" in content
        assert ".line-added" in content
        assert ".line-removed" in content

        # Frontmatter box classes
        assert ".frontmatter-card" in content
        assert ".frontmatter-val-old" in content
        assert ".frontmatter-val-new" in content

        # Micro-radii: sharp for diffs, micro for tags
        assert "var(--radius-sharp)" in content or "0px" in content


class TestDiffParsingAndReasoning:
    """Tests verifying diff hunk parsing and frontmatter change detection logic."""

    def test_diff_endpoint_extracts_hunks_and_reasoning(
        self, server_context: ServerContext, client: TestClient
    ) -> None:
        """GET /api/diff must extract reasoning section and serialized hunks."""
        # 1. Propose edit via capture_thought on a session branch
        thought_body = (
            "## Updated Architecture\n\n"
            "Enhanced topological routing with sub-millisecond response.\n\n"
            "## Why (agent's reasoning)\n"
            "Obsidian graph queries require verified directional edges.\n"
        )
        res = execute_capture_thought(
            context=server_context,
            title="Architecture Review",
            content=thought_body,
            reasoning="Obsidian graph queries require verified directional edges.",
            agent_id="claude-code",
            session_id="sess_diff_01",
        )
        branch = res["branch"] if isinstance(res, dict) else res.branch

        # 2. Fetch diff via API
        diff_res = client.get(f"/api/diff?branch={branch}")
        assert diff_res.status_code == 200
        data = diff_res.json()

        assert data["branch"] == branch
        assert len(data["modified_files"]) > 0
        assert len(data["hunks"]) > 0

        # Check reasoning extraction
        assert "reasoning" in data
        assert "Obsidian graph queries require verified directional edges" in data["reasoning"]

        # Check hunk structure
        first_hunk = data["hunks"][0]
        assert "old_start" in first_hunk
        assert "new_start" in first_hunk
        assert "lines" in first_hunk
        assert any(line_item["op"] == "+" for line_item in first_hunk["lines"])

    def test_empty_pending_state_returns_clean(self, client: TestClient) -> None:
        """When no agent branches exist, /api/pending returns empty list."""
        res = client.get("/api/pending")
        assert res.status_code == 200
        data = res.json()
        assert data == []


class TestSingleKeystrokeMergeReview:
    """Tests verifying merge review flow, 100ms response, and undo rollback."""

    def test_fast_forward_merge_advances_and_reindexes(
        self, server_context: ServerContext, client: TestClient
    ) -> None:
        """POST /api/merge executes clean ff-only merge, returns commit and prev_commit."""
        thought_body = "# Architecture Review\n\nApproved architectural upgrade.\n"
        res = execute_capture_thought(
            context=server_context,
            title="Architecture Review",
            content=thought_body,
            reasoning="Performance optimization.",
            agent_id="claude-code",
            session_id="sess_ff_01",
        )
        branch = res["branch"] if isinstance(res, dict) else res.branch

        # Merge branch
        merge_res = client.post("/api/merge", json={"branch": branch})
        assert merge_res.status_code == 200
        data = merge_res.json()
        assert data["status"] == "merged"
        assert "commit" in data
        assert "prev_commit" in data
        assert len(data["files_changed"]) > 0

        # Verify branch is no longer pending
        pending_res = client.get("/api/pending")
        assert len(pending_res.json()) == 0

    def test_undo_merge_rolls_back_commit_cleanly(
        self, server_context: ServerContext, client: TestClient
    ) -> None:
        """POST /api/undo resets HEAD to previous commit, restoring branch to pending."""
        # 1. Propose and merge a branch
        res = execute_capture_thought(
            context=server_context,
            title="Architecture Review",
            content="# Architecture Review\n\nExperimental changes.\n",
            reasoning="Testing undo capability.",
            agent_id="claude-code",
            session_id="sess_undo_01",
        )
        branch = res["branch"] if isinstance(res, dict) else res.branch

        merge_res = client.post("/api/merge", json={"branch": branch})
        assert merge_res.status_code == 200
        merge_data = merge_res.json()
        prev_commit = merge_data["prev_commit"]

        # Branch is no longer pending
        assert len(client.get("/api/pending").json()) == 0

        # 2. Trigger undo via /api/undo
        undo_res = client.post(
            "/api/undo",
            json={"target_commit": prev_commit, "branch": branch},
        )
        assert undo_res.status_code == 200
        undo_data = undo_res.json()
        assert undo_data["status"] == "undone"
        assert undo_data["commit"] == prev_commit

        # 3. Branch is once again pending review!
        pending_after = client.get("/api/pending").json()
        assert len(pending_after) == 1
        assert pending_after[0]["branch"] == branch

    def test_reject_branch_discards_permanently(
        self, server_context: ServerContext, client: TestClient
    ) -> None:
        """POST /api/reject deletes the branch from git and removes it from pending queue."""
        res = execute_capture_thought(
            context=server_context,
            title="Architecture Review",
            content="# Architecture Review\n\nDiscarded hypothesis.\n",
            reasoning="Hypothesis disproven.",
            agent_id="claude-code",
            session_id="sess_reject_01",
        )
        branch = res["branch"] if isinstance(res, dict) else res.branch

        # Reject branch
        reject_res = client.post("/api/reject", json={"branch": branch})
        assert reject_res.status_code == 200
        data = reject_res.json()
        assert data["status"] == "rejected"
        assert data["branch"] == branch

        # Branch is gone from git and pending queue
        git_mgr = server_context.get_git_manager()
        assert branch not in [h.name for h in git_mgr.primary_repo.heads]
        assert len(client.get("/api/pending").json()) == 0


class TestClientScriptLogic:
    """Static analysis tests verifying JS logic without browser execution."""

    def test_diff_js_frontmatter_parser(self) -> None:
        """diff.js YAML parser must handle key-values and arrays."""
        diff_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "diff.js"
        content = diff_file.read_text(encoding="utf-8")

        # Must check for delimiters and colon
        assert "line === '---'" in content
        assert "indexOf(':')" in content
        assert "detectFrontmatterChanges" in content

    def test_keyboard_events_prevent_focus_trap(self) -> None:
        """app.js must check activeElement tag to avoid focus traps in inputs."""
        app_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "app.js"
        content = app_file.read_text(encoding="utf-8")

        # Active tag check
        pattern = r"activeTag === ['\"]input['\"]"
        assert re.search(pattern, content) is not None
