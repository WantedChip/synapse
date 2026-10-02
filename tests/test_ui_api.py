"""
Tests for Synapse Starlette HTTP Daemon and complete REST API surface.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import git
import pytest
from starlette.testclient import TestClient

from synapse.indexer.embedder import LocalEmbedder
from synapse.server import ServerContext, parse_args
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
        config.set_value("user", "name", "Test Committer")
        config.set_value("user", "email", "test@synapse.local")

    alpha_file = vault / "Alpha.md"
    alpha_file.write_text(
        "---\n"
        "id: 2026-10-01-0900-alpha-note\n"
        "title: Alpha Note\n"
        "tags:\n"
        "  - project/synapse\n"
        "  - core\n"
        "status: reviewed\n"
        "---\n"
        "# Alpha Note\n\n"
        "Alpha Note is the core engine for [[Beta]].\n",
        encoding="utf-8",
    )

    beta_file = vault / "Beta.md"
    beta_file.write_text(
        "---\n"
        "id: 2026-10-01-0905-beta-note\n"
        "title: Beta Note\n"
        "tags:\n"
        "  - project/synapse\n"
        "status: draft\n"
        "---\n"
        "# Beta Note\n\n"
        "Beta Note links to [[Alpha]] and describes retrieval flows.\n",
        encoding="utf-8",
    )

    repo.git.add("Alpha.md", "Beta.md")
    repo.git.commit("-m", "Initial baseline commit with Alpha and Beta")

    return vault


@pytest.fixture
def server_context(
    git_vault: Path, mock_embedder: LocalEmbedder, tmp_path: Path
) -> Generator[ServerContext, None, None]:
    """Fixture providing an initialized ServerContext for API testing."""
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
    return TestClient(app, raise_server_exceptions=True)


class TestUiApiStatus:
    """Tests for GET /api/status endpoint."""

    def test_status_endpoint(self, client: TestClient, server_context: ServerContext) -> None:
        """GET /api/status returns valid status, vault path, and zero pending branches initially."""
        response = client.get("/api/status")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert Path(data["vault_path"]).resolve() == server_context.vault_path.resolve()
        assert data["pending_branches"] == 0
        assert data["index_ready"] is True
        assert data["vector_chunks_count"] > 0
        assert data["bm25_chunks_count"] > 0


class TestUiApiPendingAndDiff:
    """Tests for GET /api/pending and GET /api/diff endpoints."""

    def test_pending_endpoint_empty_and_populated(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """GET /api/pending reflects staging of agent thoughts on isolated branches."""
        # 1. Initially empty
        res = client.get("/api/pending")
        assert res.status_code == 200
        assert res.json() == []

        # 2. Stage a thought via execute_capture_thought
        execute_capture_thought(
            context=server_context,
            title="Gamma Note",
            content="Gamma Note introduces novel findings.",
            reasoning="Testing UI pending branch discovery.",
            tags=["experiment"],
            agent_id="claude",
            session_id="sess_gamma",
        )

        # 3. Query pending list
        res_after = client.get("/api/pending")
        assert res_after.status_code == 200
        branches = res_after.json()
        assert len(branches) == 1

        branch_info = branches[0]
        assert branch_info["branch"] == "agent/claude/sess_gamma"
        assert branch_info["agent_id"] == "claude"
        assert branch_info["session_id"] == "sess_gamma"
        assert "claude" in branch_info["author"].lower()
        assert len(branch_info["commit_sha"]) == 40
        assert len(branch_info["files_touched"]) == 1
        assert branch_info["files_changed"] == 1
        assert branch_info["insertions"] > 0

        # Test wrap parameter
        res_wrap = client.get("/api/pending?wrap=true")
        assert res_wrap.status_code == 200
        wrap_data = res_wrap.json()
        assert wrap_data["count"] == 1
        assert len(wrap_data["branches"]) == 1

        # Status endpoint should now report 1 pending branch
        status_res = client.get("/api/status")
        assert status_res.json()["pending_branches"] == 1

    def test_diff_endpoint_validation_and_structure(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """GET /api/diff validates parameters and returns structured diff with reasoning."""
        # 1. Missing branch parameter
        res_missing = client.get("/api/diff")
        assert res_missing.status_code == 400
        assert "Missing" in res_missing.json()["error"]

        # 2. Nonexistent branch
        res_404 = client.get("/api/diff?branch=agent/fake/sess_none")
        assert res_404.status_code == 404
        assert "not found" in res_404.json()["error"].lower()

        # 3. Stage a note with explicit reasoning
        reasoning_text = "This note establishes architectural foundation for diff rendering."
        execute_capture_thought(
            context=server_context,
            title="Delta Note",
            content="Delta Note content with details.",
            reasoning=reasoning_text,
            agent_id="codex",
            session_id="sess_delta",
        )

        branch_name = "agent/codex/sess_delta"
        res_diff = client.get(f"/api/diff?branch={branch_name}")
        assert res_diff.status_code == 200
        data = res_diff.json()

        assert data["branch"] == branch_name
        assert data["base_branch"] in ("main", "master")
        assert "diff" in data
        assert len(data["diff"]) > 0
        assert reasoning_text in data["reasoning"]

        assert isinstance(data["hunks"], list)
        assert len(data["hunks"]) > 0
        first_hunk = data["hunks"][0]
        assert "old_start" in first_hunk
        assert "new_start" in first_hunk
        assert "lines" in first_hunk

        assert isinstance(data["new_lines"], list)
        assert len(data["new_lines"]) > 0
        assert isinstance(data["files"], list)
        assert len(data["files"]) == 1
        assert data["files"][0]["path"].endswith(".md")


class TestUiApiMergeAndReject:
    """Tests for POST /api/merge and POST /api/reject endpoints."""

    def test_merge_clean_fast_forward(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """POST /api/merge executes clean fast-forward merge and triggers incremental reindex."""
        # Missing branch
        assert client.post("/api/merge", json={}).status_code == 400
        # Nonexistent branch
        assert client.post("/api/merge", json={"branch": "agent/x/y"}).status_code == 404

        # Stage new note
        execute_capture_thought(
            context=server_context,
            title="Epsilon Note",
            content="Epsilon note content for clean merge testing.",
            reasoning="Verify fast-forward merge and reindex.",
            agent_id="claude",
            session_id="sess_eps",
        )

        branch_name = "agent/claude/sess_eps"

        # Verify not indexed before merge in primary vector store
        query_vec = server_context.embedder.embed_query("Epsilon note content")
        pre_search = [
            c
            for c in server_context.vector_store.search(query_vec)
            if "epsilon" in c.note_path.lower()
        ]
        assert len(pre_search) == 0

        # Execute merge
        res_merge = client.post("/api/merge", json={"branch": branch_name})
        assert res_merge.status_code == 200
        merge_data = res_merge.json()
        assert merge_data["status"] == "merged"
        assert len(merge_data["commit"]) == 40
        assert len(merge_data["files_changed"]) == 1

        # Verify branch is no longer pending
        pending = client.get("/api/pending").json()
        assert not any(b["branch"] == branch_name for b in pending)

        # Verify incremental reindexing succeeded
        post_search = [
            c
            for c in server_context.vector_store.search(query_vec)
            if "epsilon" in c.note_path.lower()
        ]
        assert len(post_search) > 0
        assert any("epsilon" in r.note_path.lower() for r in post_search)
        bm25_hits = server_context.bm25_index.search("Epsilon note content")
        assert len(bm25_hits) > 0

    def test_merge_conflict_returns_409(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """POST /api/merge returns HTTP 409 with conflict hunks when merge conflicts occur."""
        git_mgr = server_context.get_git_manager()
        primary_repo = git_mgr.primary_repo
        base_branch = git_mgr.get_default_branch()

        # 1. Create agent branch modifying Alpha.md
        agent_branch = "agent/claude/sess_conflict"
        primary_repo.git.checkout("-b", agent_branch, base_branch)
        alpha_path = server_context.vault_path / "Alpha.md"
        alpha_path.write_text(
            "# Alpha Modified By Agent\n\nAgent line in conflict.\n", encoding="utf-8"
        )
        primary_repo.git.add("Alpha.md")
        primary_repo.git.commit("-m", "Agent commit to Alpha")

        # 2. Return to base branch and make conflicting change
        primary_repo.git.checkout(base_branch)
        alpha_path.write_text(
            "# Alpha Modified By User\n\nUser line in conflict.\n", encoding="utf-8"
        )
        primary_repo.git.add("Alpha.md")
        primary_repo.git.commit("-m", "User commit to Alpha")

        # 3. Call POST /api/merge
        res = client.post("/api/merge", json={"branch": agent_branch})
        assert res.status_code == 409
        conflict_data = res.json()
        assert conflict_data["status"] == "conflict"
        assert "conflicts" in conflict_data
        assert len(conflict_data["conflicts"]) > 0

        first_conf = conflict_data["conflicts"][0]
        assert first_conf["file"] == "Alpha.md"
        assert "<<<<<<<" in first_conf["conflict_content"]
        assert "=======" in first_conf["conflict_content"]
        assert ">>>>>>>" in first_conf["conflict_content"]
        assert len(first_conf["hunks"]) > 0

    def test_reject_branch(self, client: TestClient, server_context: ServerContext) -> None:
        """POST /api/reject deletes branch via git branch -D and records ledger event."""
        # Missing branch
        assert client.post("/api/reject", json={}).status_code == 400
        # Nonexistent branch
        assert client.post("/api/reject", json={"branch": "agent/none/sess"}).status_code == 404

        # Stage branch
        execute_capture_thought(
            context=server_context,
            title="Zeta Note",
            content="Zeta content to be discarded.",
            reasoning="Testing branch rejection.",
            agent_id="researcher",
            session_id="sess_zeta",
        )
        branch_name = "agent/researcher/sess_zeta"

        # Verify present in pending
        pending = client.get("/api/pending").json()
        assert any(b["branch"] == branch_name for b in pending)

        # Reject branch
        res_reject = client.post("/api/reject", json={"branch": branch_name})
        assert res_reject.status_code == 200
        assert res_reject.json()["status"] == "rejected"

        # Verify branch is deleted from repo and pending
        heads = [h.name for h in server_context.get_git_manager().primary_repo.heads]
        assert branch_name not in heads
        pending_after = client.get("/api/pending").json()
        assert not any(b["branch"] == branch_name for b in pending_after)


class TestUiApiConflictResolution:
    """Tests for POST /api/resolve_conflict endpoint."""

    def test_resolve_conflict_stages_and_commits(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """POST /api/resolve_conflict commits user resolution and triggers incremental reindex."""
        assert client.post("/api/resolve_conflict", json={}).status_code == 400
        assert (
            client.post(
                "/api/resolve_conflict", json={"branch": "b", "resolved_files": "not_a_dict"}
            ).status_code
            == 400
        )

        git_mgr = server_context.get_git_manager()
        primary_repo = git_mgr.primary_repo
        base_branch = git_mgr.get_default_branch()

        agent_branch = "agent/worker/sess_res"
        primary_repo.git.checkout("-b", agent_branch, base_branch)
        b_file = server_context.vault_path / "Beta.md"
        b_file.write_text("# Beta Agent\n\nWorker content.\n", encoding="utf-8")
        primary_repo.git.add("Beta.md")
        primary_repo.git.commit("-m", "Worker commit")

        primary_repo.git.checkout(base_branch)
        b_file.write_text("# Beta User\n\nUser content.\n", encoding="utf-8")
        primary_repo.git.add("Beta.md")
        primary_repo.git.commit("-m", "User commit")

        # Resolve conflict
        resolved_text = "# Beta Resolved Note\n\nResolved together harmoniously.\n"
        res = client.post(
            "/api/resolve_conflict",
            json={
                "branch": agent_branch,
                "resolved_files": {
                    "Beta.md": resolved_text,
                },
            },
        )
        assert res.status_code == 200
        res_data = res.json()
        assert res_data["status"] == "resolved"
        assert len(res_data["commit"]) == 40

        # Verify file content on disk in vault
        disk_content = (server_context.vault_path / "Beta.md").read_text(encoding="utf-8")
        assert disk_content == resolved_text

        # Verify merge commit has 2 parents
        parents = primary_repo.head.commit.parents
        assert len(parents) == 2

        # Verify incremental reindex indexed resolved text
        beta_chunks = server_context.vector_store.get_by_note_path("Beta.md")
        assert len(beta_chunks) > 0
        assert any("harmoniously" in c.content for c in beta_chunks)
        bm25_hits = server_context.bm25_index.search("harmoniously")
        assert len(bm25_hits) > 0


class TestUiApiGraphAndLedger:
    """Tests for GET /api/graph and GET /api/ledger endpoints."""

    def test_graph_endpoint_seed_and_global(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """GET /api/graph returns D3 canvas nodes and edges for seed notes and global view."""
        # 1. Seed note graph
        res_seed = client.get("/api/graph?note=Alpha.md&depth=2")
        assert res_seed.status_code == 200
        data_seed = res_seed.json()
        assert "nodes" in data_seed
        assert "edges" in data_seed
        assert any(n["id"] == "Alpha.md" for n in data_seed["nodes"])

        # 2. Global graph
        res_global = client.get("/api/graph")
        assert res_global.status_code == 200
        data_global = res_global.json()
        assert len(data_global["nodes"]) >= 2
        assert len(data_global["edges"]) >= 1

    def test_ledger_endpoint_querying(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """GET /api/ledger returns recent ledger events from LedgerManager."""
        # Record a test event
        server_context.ledger.record(
            agent_id="test_agent",
            session_id="test_sess",
            tool_name="test_tool",
            result_summary="Testing ledger endpoint.",
        )

        res = client.get("/api/ledger")
        assert res.status_code == 200
        events = res.json()
        assert isinstance(events, list)
        assert len(events) >= 1
        assert any(e["tool_name"] == "test_tool" for e in events)

        # Test limit and wrap
        res_limit = client.get("/api/ledger?limit=1&wrap=true")
        assert res_limit.status_code == 200
        wrap_data = res_limit.json()
        assert wrap_data["count"] == 1
        assert len(wrap_data["events"]) == 1


class TestUiApiSearchAndStatic:
    """Tests for POST /api/search, static file serving, and CORS."""

    def test_search_and_query_alias(
        self, client: TestClient, server_context: ServerContext
    ) -> None:
        """POST /api/search and POST /api/query return hybrid results with score breakdowns."""
        # Missing query
        assert client.post("/api/search", json={}).status_code == 400

        # Valid query
        res = client.post("/api/search", json={"query": "core engine Alpha", "top_k": 5})
        assert res.status_code == 200
        data = res.json()
        assert data["query"] == "core engine Alpha"
        assert "results" in data
        assert len(data["results"]) > 0

        first_hit = data["results"][0]
        assert "note_path" in first_hit
        assert "score" in first_hit
        assert "vector_score" in first_hit
        assert "bm25_score" in first_hit
        assert "graph_boost" in first_hit

        # Test query alias
        res_alias = client.post("/api/query", json={"query": "core engine Alpha", "top_k": 5})
        assert res_alias.status_code == 200
        assert res_alias.json()["count"] == data["count"]

    def test_static_files_served(self, client: TestClient) -> None:
        """Static directory synapse/ui is mounted at root / serving HTML, CSS, and JS."""
        # Root index.html
        res_index = client.get("/")
        assert res_index.status_code == 200
        assert "text/html" in res_index.headers["content-type"]
        assert "Synapse Cockpit" in res_index.text

        # CSS
        res_css = client.get("/css/style.css")
        assert res_css.status_code == 200
        assert "text/css" in res_css.headers["content-type"]

        # JS
        res_js = client.get("/js/app.js")
        assert res_js.status_code == 200

    def test_cors_headers(self, client: TestClient) -> None:
        """Local origins are permitted while non-local origins are rejected."""
        # Allowed local origin
        res_local = client.options(
            "/api/status",
            headers={
                "Origin": "http://localhost:8765",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert res_local.headers.get("access-control-allow-origin") == "http://localhost:8765"

        # Disallowed remote origin
        res_remote = client.options(
            "/api/status",
            headers={
                "Origin": "http://external-untrusted-domain.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert res_remote.headers.get("access-control-allow-origin") is None

    def test_cli_ui_subcommand(self) -> None:
        """CLI parser handles synapse ui subcommand and options."""
        args = parse_args(["ui", "--port", "9876", "--host", "127.0.0.1", "--no-open"])
        assert args.command == "ui"
        assert args.port == 9876
        assert args.host == "127.0.0.1"
        assert args.open_browser is False
