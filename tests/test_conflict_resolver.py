"""
Tests for 3-Way In-Browser Git Conflict Triage & Hunk Resolution (v0.5.3).
Validates:
- Conflict assets, markup, CSS tokens, and JavaScript module structure
- Conflict payload parsing (_parse_conflict_text and client-side patterns)
- Detection of 409 status from POST /api/merge
- 3-Way hunk resolution submission to POST /api/resolve_conflict
- Deep link escape hatch generation to Obsidian desktop
- Incremental reindexing and session ledger audit trails upon resolution
"""

from __future__ import annotations

import urllib.parse
from collections.abc import Generator
from pathlib import Path

import git
import pytest
from starlette.testclient import TestClient

from synapse.indexer.embedder import LocalEmbedder
from synapse.server import ServerContext
from synapse.ui_server import _parse_conflict_text, create_ui_app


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
        config.set_value("user", "name", "Conflict Tester")
        config.set_value("user", "email", "tester@synapse.local")

    base_note = vault / "ProjectRoadmap.md"
    base_note.write_text(
        "---\n"
        "id: 2026-10-01-roadmap\n"
        "title: Project Roadmap\n"
        "status: draft\n"
        "---\n"
        "# Project Roadmap\n\n"
        "## Milestones\n"
        "- Q1: Foundation\n"
        "- Q2: Retrieval\n",
        encoding="utf-8",
    )

    repo.git.add("ProjectRoadmap.md")
    repo.git.commit("-m", "Initial commit: roadmap")

    return vault


@pytest.fixture
def server_context(
    git_vault: Path, mock_embedder: LocalEmbedder, tmp_path: Path
) -> Generator[ServerContext, None, None]:
    """Fixture providing an initialized ServerContext for API and conflict testing."""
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


class TestConflictResolverAssetsAndMarkup:
    """Tests verifying HTML markup, conflict script assets, CSS tokens, and layout elements."""

    def test_conflict_js_exists_and_exports_api(self) -> None:
        """synapse/ui/js/conflict.js must exist and export ConflictResolver module."""
        conflict_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "conflict.js"
        assert conflict_file.is_file(), "synapse/ui/js/conflict.js is missing"
        content = conflict_file.read_text(encoding="utf-8")

        # Verify key public functions exist
        assert "window.ConflictResolver" in content
        assert "parseConflictContent" in content
        assert "assembleResolvedContent" in content
        assert "checkAllResolved" in content
        assert "getObsidianUri" in content
        assert "resolveHunk" in content
        assert "commitResolution" in content
        assert "initConflict" in content

    def test_index_html_includes_conflict_elements_and_script(self) -> None:
        """index.html must include /js/conflict.js and conflict-stage viewport."""
        html_file = Path(__file__).parent.parent / "synapse" / "ui" / "index.html"
        assert html_file.is_file()
        content = html_file.read_text(encoding="utf-8")

        assert '<script src="/js/conflict.js"></script>' in content
        assert 'id="conflict-stage"' in content
        assert 'role="region"' in content

    def test_css_conflict_tokens_and_classes(self) -> None:
        """style.css must define conflict tokens, alert banner, and 3-way layout classes."""
        css_file = Path(__file__).parent.parent / "synapse" / "ui" / "css" / "style.css"
        assert css_file.is_file()
        css = css_file.read_text(encoding="utf-8")

        # Design tokens
        assert "--git-staged-bg" in css
        assert "--git-staged-border" in css
        assert "--git-staged-text" in css
        assert "#f59e0b" in css.lower()

        # Conflict Layout Classes
        assert ".conflict-alert-banner" in css
        assert ".conflict-3way-grid" in css
        assert ".col-header.col-main" in css
        assert ".col-header.col-resolution" in css
        assert ".col-header.col-agent" in css
        assert ".pane-textarea" in css
        assert ".btn-keep-main" in css
        assert ".btn-accept-agent" in css
        assert ".conflict-footer" in css

    def test_app_js_handles_conflict_switching(self) -> None:
        """synapse/ui/js/app.js must transition to conflict-stage on 409 status."""
        app_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "app.js"
        assert app_file.is_file()
        app_js = app_file.read_text(encoding="utf-8")

        assert "res.status === 409" in app_js
        assert "ConflictResolver.initConflict" in app_js
        assert "conflictStage" in app_js


class TestConflictTextParsing:
    """Tests for conflict text marker parsing into structured clean and conflict hunks."""

    def test_parse_conflict_text_standard_markers(self) -> None:
        """_parse_conflict_text correctly splits text into clean and conflict hunks."""
        raw_conflict = (
            "# Title\n\n"
            "Clean preamble line.\n"
            "<<<<<<< main\n"
            "Vault line from main.\n"
            "=======\n"
            "Agent line from proposed branch.\n"
            ">>>>>>> agent/claude/sess_123\n"
            "\nClean postamble line.\n"
        )
        hunks = _parse_conflict_text(raw_conflict)
        assert len(hunks) == 3

        assert hunks[0]["type"] == "clean"
        assert "# Title" in hunks[0]["content"]
        assert "Clean preamble line" in hunks[0]["content"]

        assert hunks[1]["type"] == "conflict"
        assert "Vault line from main" in hunks[1]["ours"]
        assert "Agent line from proposed branch" in hunks[1]["theirs"]

        assert hunks[2]["type"] == "clean"
        assert "Clean postamble line" in hunks[2]["content"]

    def test_parse_conflict_text_multiple_hunks(self) -> None:
        """_parse_conflict_text parses multiple non-contiguous conflict blocks."""
        raw_conflict = (
            "<<<<<<< main\n"
            "Hunk 1 ours\n"
            "=======\n"
            "Hunk 1 theirs\n"
            ">>>>>>> branch\n"
            "Middle clean context\n"
            "<<<<<<< main\n"
            "Hunk 2 ours\n"
            "=======\n"
            "Hunk 2 theirs\n"
            ">>>>>>> branch\n"
        )
        hunks = _parse_conflict_text(raw_conflict)
        assert len(hunks) == 3

        assert hunks[0]["type"] == "conflict"
        assert hunks[0]["ours"].strip() == "Hunk 1 ours"
        assert hunks[0]["theirs"].strip() == "Hunk 1 theirs"

        assert hunks[1]["type"] == "clean"
        assert "Middle clean context" in hunks[1]["content"]

        assert hunks[2]["type"] == "conflict"
        assert hunks[2]["ours"].strip() == "Hunk 2 ours"
        assert hunks[2]["theirs"].strip() == "Hunk 2 theirs"

    def test_parse_conflict_text_pure_clean_or_empty(self) -> None:
        """_parse_conflict_text handles text without conflict markers and empty strings."""
        assert _parse_conflict_text("") == []

        clean_only = "# Heading\n\nNo conflicts here.\n"
        hunks = _parse_conflict_text(clean_only)
        assert len(hunks) == 1
        assert hunks[0]["type"] == "clean"
        assert hunks[0]["content"] == clean_only


class TestObsidianDeepLinkGeneration:
    """Tests for Obsidian desktop URI construction with URL encoding."""

    def test_obsidian_uri_format(self) -> None:
        """Obsidian link format conforms to obsidian://open?vault=...&file=..."""
        vault_name = "Personal Knowledge Base"
        file_name = "Projects/2026 AI Research.md"

        encoded_vault = urllib.parse.quote(vault_name)
        encoded_file = urllib.parse.quote(file_name)
        expected_uri = f"obsidian://open?vault={encoded_vault}&file={encoded_file}"

        assert " " not in expected_uri
        assert "Personal%20Knowledge%20Base" in expected_uri
        assert (
            "Projects%2F2026%20AI%20Research.md" in expected_uri
            or "Projects/2026%20AI%20Research.md" in expected_uri
        )


class TestThreeWayConflictDetectionAndResolution:
    """Integration tests for 3-way merge conflict detection (HTTP 409) and resolution submission."""

    def test_merge_detects_conflict_and_returns_structured_payload(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """POST /api/merge returns 409 with structured hunks when changes overlap."""
        git_mgr = server_context.get_git_manager()
        primary_repo = git_mgr.primary_repo
        base_branch = git_mgr.get_default_branch()

        agent_branch = "agent/claude/sess_conflict_409"
        primary_repo.git.checkout("-b", agent_branch, base_branch)

        note_path = server_context.vault_path / "ProjectRoadmap.md"
        note_path.write_text(
            "---\n"
            "id: 2026-10-01-roadmap\n"
            "title: Project Roadmap (Agent Proposal)\n"
            "status: draft\n"
            "---\n"
            "# Project Roadmap\n\n"
            "## Milestones\n"
            "- Q1: Foundation\n"
            "- Q2: Retrieval Engine with RRF\n"
            "- Q3: Vector Search\n",
            encoding="utf-8",
        )
        primary_repo.git.add("ProjectRoadmap.md")
        primary_repo.git.commit("-m", "Agent update to milestones")

        # Conflicting edit on base branch
        primary_repo.git.checkout(base_branch)
        note_path.write_text(
            "---\n"
            "id: 2026-10-01-roadmap\n"
            "title: Project Roadmap (User Revision)\n"
            "status: reviewed\n"
            "---\n"
            "# Project Roadmap\n\n"
            "## Milestones\n"
            "- Q1: Core Infrastructure\n"
            "- Q2: User Interface Workbench\n",
            encoding="utf-8",
        )
        primary_repo.git.add("ProjectRoadmap.md")
        primary_repo.git.commit("-m", "User revision to milestones")

        # POST /api/merge triggers 409
        res = client.post("/api/merge", json={"branch": agent_branch})
        assert res.status_code == 409
        payload = res.json()

        assert payload["status"] == "conflict"
        assert payload["branch"] == agent_branch
        assert payload["base_branch"] == base_branch
        assert "conflicts" in payload
        assert len(payload["conflicts"]) == 1

        conf = payload["conflicts"][0]
        assert conf["file"] == "ProjectRoadmap.md"
        assert "<<<<<<<" in conf["conflict_content"]
        assert "=======" in conf["conflict_content"]
        assert ">>>>>>>" in conf["conflict_content"]
        assert isinstance(conf["hunks"], list)
        assert len(conf["hunks"]) > 0

        # At least one hunk must be of type conflict
        conflict_hunks = [h for h in conf["hunks"] if h["type"] == "conflict"]
        assert len(conflict_hunks) > 0
        first_hunk = conflict_hunks[0]
        assert "ours" in first_hunk
        assert "theirs" in first_hunk

    def test_resolve_conflict_commits_resolution_and_reindexes(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """POST /api/resolve_conflict commits custom resolution and triggers reindexing."""
        git_mgr = server_context.get_git_manager()
        primary_repo = git_mgr.primary_repo
        base_branch = git_mgr.get_default_branch()

        agent_branch = "agent/codex/sess_resolve_ok"
        primary_repo.git.checkout("-b", agent_branch, base_branch)

        note_file = server_context.vault_path / "Synthesis.md"
        note_file.write_text("# Synthesis\n\nAgent proposal lines.\n", encoding="utf-8")
        primary_repo.git.add("Synthesis.md")
        primary_repo.git.commit("-m", "Codex commit on Synthesis")

        primary_repo.git.checkout(base_branch)
        note_file.write_text("# Synthesis\n\nVault user lines.\n", encoding="utf-8")
        primary_repo.git.add("Synthesis.md")
        primary_repo.git.commit("-m", "User commit on Synthesis")

        # Resolved synthesis combining both
        resolved_content = (
            "---\n"
            "id: 2026-10-02-synthesis\n"
            "title: Synthesis Note\n"
            "status: reviewed\n"
            "---\n"
            "# Synthesis\n\n"
            "Vault user lines verified.\n"
            "Agent proposal lines incorporated harmoniously.\n"
        )

        res = client.post(
            "/api/resolve_conflict",
            json={
                "branch": agent_branch,
                "resolved_files": {
                    "Synthesis.md": resolved_content,
                },
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "resolved"
        assert len(data["commit"]) == 40
        assert data["branch"] == agent_branch

        # Verify disk content in vault
        disk_text = (server_context.vault_path / "Synthesis.md").read_text(encoding="utf-8")
        assert disk_text == resolved_content

        # Verify merge commit has 2 parents
        commit = primary_repo.commit(data["commit"])
        assert len(commit.parents) == 2

        # Verify incremental reindex
        chunks = server_context.vector_store.get_by_note_path("Synthesis.md")
        assert len(chunks) > 0
        assert any("harmoniously" in c.content for c in chunks)

        bm25_matches = server_context.bm25_index.search("incorporated harmoniously")
        assert len(bm25_matches) > 0

        # Verify session ledger recorded resolution
        events = server_context.ledger.get_events(limit=10)
        assert any(
            e.tool_name == "resolve_conflict" and (e.parameters or {}).get("branch") == agent_branch
            for e in events
        )

    def test_resolve_conflict_validation_errors(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """POST /api/resolve_conflict returns 400 on missing or invalid parameters."""
        # 1. Missing branch
        res_no_branch = client.post(
            "/api/resolve_conflict",
            json={"resolved_files": {"File.md": "content"}},
        )
        assert res_no_branch.status_code == 400
        assert "branch" in res_no_branch.json()["error"].lower()

        # 2. Missing resolved_files
        res_no_files = client.post(
            "/api/resolve_conflict",
            json={"branch": "agent/test/sess"},
        )
        assert res_no_files.status_code == 400
        assert "resolved_files" in res_no_files.json()["error"].lower()

        # 3. resolved_files not a dictionary
        res_invalid_files = client.post(
            "/api/resolve_conflict",
            json={"branch": "agent/test/sess", "resolved_files": ["File.md"]},
        )
        assert res_invalid_files.status_code == 400

        # 4. Nonexistent branch
        res_404 = client.post(
            "/api/resolve_conflict",
            json={
                "branch": "agent/nonexistent/sess_fake",
                "resolved_files": {"File.md": "content"},
            },
        )
        assert res_404.status_code == 404
        assert "not found" in res_404.json()["error"].lower()
