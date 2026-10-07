"""
Release verification smoke test suite for Synapse (v1.0.3).

Exercises the complete end-to-end Synapse lifecycle across:
- Mock Obsidian vault initialization (Git repo, notes, wikilinks, tags)
- Configuration bootstrapping, indexing pipeline, LanceDB vector store,
  SQLite graph store, and append-only ledger
- Hybrid retrieval with topological graph boosting and tag filtering
- Isolated branch-per-session write path (`capture_thought` & `propose_edit`)
- Shadow worktree diff preview and unmerged branch inspection (`list_pending`)
- Fast-forward branch merge and incremental reindexing
- Starlette local UI daemon (`GET /`, `GET /api/status`, `GET /api/graph`, `GET /api/ledger`)
- Async MCP ClientSession protocol execution
- Static security headers and offline assets insulation
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import git
import pytest
from mcp.client.session import ClientSession
from starlette.testclient import TestClient

from synapse.indexer.embedder import LocalEmbedder
from synapse.server import ServerContext
from synapse.tools import (
    execute_capture_thought,
    execute_list_pending,
    execute_propose_edit,
    execute_search_vault,
    set_current_context,
)
from synapse.ui_server import create_ui_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def deterministic_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic 384-dimensional vector generator for offline smoke testing."""
    return [[0.05] * 384 for _ in texts]


@pytest.fixture
def mock_embedder() -> LocalEmbedder:
    """Fixture providing a deterministic local embedder without network access."""
    return LocalEmbedder(embed_fn=deterministic_embed_fn)


@pytest.fixture
def smoke_vault(tmp_path: Path) -> Path:
    """
    Fixture providing an initialized Git repository Obsidian vault with baseline notes.

    Note topology:
    - Architecture.md: Core note. Links to [[Storage]] and [[Retrieval]].
    - Storage.md: Storage note. Links to [[Architecture]].
    - Retrieval.md: Retrieval note. Links to [[Architecture]] and [[Storage]].
    """
    vault = tmp_path / "mock_vault"
    vault.mkdir(parents=True, exist_ok=True)

    repo = git.Repo.init(str(vault))
    with repo.config_writer() as config:
        config.set_value("user", "name", "Smoke Test Operator")
        config.set_value("user", "email", "operator@synapse.local")

    arch_file = vault / "Architecture.md"
    arch_file.write_text(
        "---\n"
        "id: 2026-10-01-1000-arch\n"
        "title: System Architecture\n"
        "tags:\n"
        "  - project/synapse\n"
        "  - core\n"
        "status: reviewed\n"
        "---\n"
        "# System Architecture\n\n"
        "Synapse coordinates local knowledge retrieval across [[Storage]] and [[Retrieval]].\n"
        "The core pipeline supports atomic agent draft staging and graph boosting.\n",
        encoding="utf-8",
    )

    storage_file = vault / "Storage.md"
    storage_file.write_text(
        "---\n"
        "id: 2026-10-01-1005-storage\n"
        "title: Storage Layer\n"
        "tags:\n"
        "  - backend\n"
        "  - storage\n"
        "status: reviewed\n"
        "---\n"
        "# Storage Layer\n\n"
        "Storage layer persists vectors into LanceDB and relational graph into SQLite.\n"
        "Baseline persistent storage configuration line for patch testing.\n"
        "Links back to [[Architecture]].\n",
        encoding="utf-8",
    )

    retrieval_file = vault / "Retrieval.md"
    retrieval_file.write_text(
        "---\n"
        "id: 2026-10-01-1010-retrieval\n"
        "title: Hybrid Retrieval\n"
        "tags:\n"
        "  - search\n"
        "  - backend\n"
        "status: reviewed\n"
        "---\n"
        "# Hybrid Retrieval\n\n"
        "Hybrid retrieval merges dense semantic vectors and sparse BM25 indices.\n"
        "Referenced by [[Architecture]] and links to [[Storage]].\n",
        encoding="utf-8",
    )

    repo.git.add(all=True)
    repo.index.commit("Initial commit on main: Architecture, Storage, and Retrieval notes")

    try:
        if repo.active_branch.name != "main":
            repo.git.branch("-M", "main")
    except Exception:
        pass

    repo.close()
    return vault


@pytest.fixture
def smoke_context(
    smoke_vault: Path, mock_embedder: LocalEmbedder, tmp_path: Path
) -> Generator[ServerContext, None, None]:
    """Fixture providing an initialized ServerContext for smoke testing."""
    db_dir = tmp_path / "synapse_data"
    db_dir.mkdir(parents=True, exist_ok=True)

    ctx = ServerContext(
        vault_path=smoke_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    ctx.initialize(force_reindex=True, start_watcher=False)
    set_current_context(ctx)

    yield ctx

    ctx.shutdown()


@asynccontextmanager
async def client_session_for_context(
    context: ServerContext,
) -> AsyncIterator[ClientSession]:
    """Helper async context manager providing an in-memory MCP client session."""
    lowlevel_srv = context.mcp_server._lowlevel_server

    s2c_send, s2c_recv = anyio.create_memory_object_stream[Any](100)
    c2s_send, c2s_recv = anyio.create_memory_object_stream[Any](100)

    async with anyio.create_task_group() as tg:

        async def _run_server() -> None:
            await lowlevel_srv.run(
                c2s_recv,
                s2c_send,
                lowlevel_srv.create_initialization_options(),
                raise_exceptions=False,
            )

        tg.start_soon(_run_server)

        async with ClientSession(s2c_recv, c2s_send) as session:
            await session.initialize()
            try:
                yield session
            finally:
                tg.cancel_scope.cancel()


def _parse_list_results(call_res: Any) -> list[dict[str, Any]]:
    """Parse list results from FastMCP call response."""
    if call_res.structured_content and "result" in call_res.structured_content:
        return list(call_res.structured_content["result"])
    if call_res.content:
        items: list[dict[str, Any]] = []
        for c in call_res.content:
            data = json.loads(c.text)
            if isinstance(data, list):
                items.extend(data)
            elif isinstance(data, dict):
                items.append(data)
        return items
    return []


def _parse_dict_result(call_res: Any) -> dict[str, Any]:
    """Parse single dict result from FastMCP call response."""
    if call_res.structured_content and "result" in call_res.structured_content:
        return dict(call_res.structured_content["result"])
    if call_res.content:
        return dict(json.loads(call_res.content[0].text))
    return {}


class TestSmokeLifecycleSyncAndUi:
    """Comprehensive smoke test validating the complete Synapse lifecycle end-to-end."""

    def test_smoke_end_to_end_synapse_lifecycle(
        self, smoke_vault: Path, smoke_context: ServerContext
    ) -> None:
        """
        Execute end-to-end integration lifecycle:
        1. Bootstrap Synapse configuration, indexer, vector store, graph store, and ledger.
        2. Verify hybrid retrieval and graph boosting with search_vault.
        3. Call capture_thought to stage a note on an isolated agent branch in .synapse/worktree.
        4. Call propose_edit to patch an existing note on the agent branch.
        5. Verify diff preview and inspect unmerged branches via list_pending.
        6. Fast-forward merge the draft branch via REST API and verify incremental reindexing.
        7. Start local UI app and confirm HTTP 200 on GET / and GET /api/status.
        8. Confirm clean resource disposal.
        """
        # Step 1: Verify bootstrap indexing & database readiness
        assert smoke_context.is_running is True
        assert smoke_context.vector_store.count() > 0
        assert smoke_context.graph_store.count_nodes() >= 3
        assert smoke_context.graph_store.count_edges() >= 3
        assert smoke_context.bm25_index.count() > 0

        # Step 2: Call search_vault to verify hybrid retrieval and graph boosting
        search_results = execute_search_vault(
            context=smoke_context,
            query="Architecture storage retrieval",
            top_k=5,
        )
        assert len(search_results) > 0

        expected_keys = {
            "note_path",
            "header_path",
            "content_snippet",
            "score",
            "vector_score",
            "bm25_score",
            "graph_boost",
            "status",
        }
        for item in search_results:
            assert expected_keys.issubset(item.keys())
            assert isinstance(item["score"], float)
            assert item["score"] > 0.0

        # Verify graph boosting: Architecture.md is linked from Storage.md and Retrieval.md
        arch_item = next(
            (r for r in search_results if r["note_path"] == "Architecture.md"),
            None,
        )
        assert arch_item is not None
        assert arch_item["graph_boost"] > 0.0

        # Verify tag filtering
        storage_filtered = execute_search_vault(
            context=smoke_context,
            query="Storage",
            tag_filter="storage",
        )
        assert len(storage_filtered) > 0
        assert all(r["note_path"] == "Storage.md" for r in storage_filtered)

        # Step 3: Call capture_thought to stage a note on an agent branch in .synapse/worktree
        agent_id = "smoke_agent"
        session_id = "smoke_session_01"
        branch_name = f"agent/{agent_id}/{session_id}"

        capture_res = execute_capture_thought(
            context=smoke_context,
            title="Memory Cache Strategy",
            content="In-memory LRU cache to accelerate graph traversals and frequent searches.",
            reasoning="Optimize high-frequency topological queries during multi-agent sessions.",
            tags=["caching", "optimization"],
            links=["Architecture"],
            agent_id=agent_id,
            session_id=session_id,
        )

        assert capture_res["status"] == "staged"
        assert capture_res["branch"] == branch_name
        assert "memory-cache-strategy.md" in capture_res["note_path"].lower()
        assert len(capture_res["commit_sha"]) == 40

        # Critical Git isolation check: primary vault working tree must NOT have the new note
        primary_new_note = smoke_vault / capture_res["note_path"]
        assert not primary_new_note.exists(), (
            "Primary vault must remain untouched before human review/merge"
        )

        # Step 4: Call propose_edit to patch an existing note (Storage.md)
        storage_file = smoke_vault / "Storage.md"
        orig_storage_content = storage_file.read_text(encoding="utf-8")
        assert "Baseline persistent storage configuration line" in orig_storage_content

        patch_diff = (
            "--- a/Storage.md\n"
            "+++ b/Storage.md\n"
            "@@ -10,3 +10,4 @@\n"
            " Baseline persistent storage configuration line for patch testing.\n"
            "+High durability WAL mode enabled by smoke agent edit.\n"
        )

        edit_res = execute_propose_edit(
            context=smoke_context,
            note_path="Storage.md",
            diff_or_patch=patch_diff,
            reasoning="Add WAL mode durability enhancement.",
            agent_id=agent_id,
            session_id=session_id,
        )

        assert edit_res["status"] == "staged"
        assert edit_res["branch"] == branch_name
        assert edit_res["note_path"] == "Storage.md"
        assert len(edit_res["commit_sha"]) == 40
        assert "+High durability WAL mode enabled" in edit_res["diff_preview"]

        # Critical Git isolation check: primary vault Storage.md must be unmodified
        assert "High durability WAL mode enabled" not in storage_file.read_text(encoding="utf-8")

        # Step 5: Verify diff preview and inspect unmerged branches via list_pending
        pending_branches = execute_list_pending(context=smoke_context)
        assert len(pending_branches) == 1

        branch_info = pending_branches[0]
        assert branch_info["branch"] == branch_name
        assert branch_info["agent_id"] == agent_id
        assert branch_info["session_id"] == session_id
        assert branch_info["files_changed"] == 2
        assert len(branch_info["commit_sha"]) == 40
        assert any("Storage.md" in f for f in branch_info["modified_files"])
        assert any("memory-cache-strategy" in f.lower() for f in branch_info["modified_files"])

        # Inspect diff preview directly from GitWorktreeManager
        git_mgr = smoke_context.get_git_manager()
        branch_diff = git_mgr.get_branch_diff(branch_name)
        assert "+High durability WAL mode enabled" in branch_diff
        assert (
            "memory-cache-strategy" in branch_diff.lower()
            or "memory cache strategy" in branch_diff.lower()
        )

        # Step 6: Start local UI app (TestClient) and inspect diff endpoint
        app = create_ui_app(context=smoke_context)
        client = TestClient(app, raise_server_exceptions=True)

        res_diff = client.get(f"/api/diff?branch={branch_name}")
        assert res_diff.status_code == 200
        diff_data = res_diff.json()
        assert diff_data["branch"] == branch_name
        assert len(diff_data["hunks"]) > 0
        assert "reasoning" in diff_data
        assert (
            "topological" in diff_data["reasoning"].lower()
            or "queries" in diff_data["reasoning"].lower()
            or "wal" in diff_data["reasoning"].lower()
        )

        # Step 7: Fast-forward merge the draft branch and verify incremental reindexing
        res_merge = client.post("/api/merge", json={"branch": branch_name})
        assert res_merge.status_code == 200
        merge_data = res_merge.json()
        assert merge_data["status"] == "merged"
        assert len(merge_data["commit"]) == 40
        assert merge_data["branch"] == branch_name
        assert len(merge_data["files_changed"]) == 2

        # Verify branch is no longer pending
        assert len(execute_list_pending(context=smoke_context)) == 0
        pending_after_merge = client.get("/api/pending").json()
        assert len(pending_after_merge) == 0

        # Verify primary vault working tree now reflects merged changes
        assert primary_new_note.exists()
        assert "High durability WAL mode enabled" in storage_file.read_text(encoding="utf-8")

        # Verify incremental reindexing succeeded across vector store and BM25 index
        reindexed_new_note = execute_search_vault(
            context=smoke_context,
            query="Memory Cache Strategy LRU",
            top_k=5,
        )
        assert any("memory-cache-strategy" in r["note_path"].lower() for r in reindexed_new_note)

        reindexed_patch = execute_search_vault(
            context=smoke_context,
            query="WAL mode enabled durability",
            top_k=5,
        )
        assert any(r["note_path"] == "Storage.md" for r in reindexed_patch)

        bm25_hits = smoke_context.bm25_index.search("WAL mode enabled")
        assert len(bm25_hits) > 0

        # Step 8: Verify local UI server endpoints
        # GET /
        res_root = client.get("/")
        assert res_root.status_code == 200
        assert "text/html" in res_root.headers.get("content-type", "")
        assert "<!DOCTYPE html>" in res_root.text or "Synapse" in res_root.text

        # GET /api/status
        res_status = client.get("/api/status")
        assert res_status.status_code == 200
        status_data = res_status.json()
        assert status_data["status"] == "ok"
        assert status_data["pending_branches"] == 0
        assert status_data["index_ready"] is True
        assert status_data["vector_chunks_count"] > 0
        assert status_data["bm25_chunks_count"] > 0

        # GET /api/graph
        res_graph = client.get("/api/graph")
        assert res_graph.status_code == 200
        graph_data = res_graph.json()
        assert "nodes" in graph_data
        assert "edges" in graph_data
        node_ids = {n["id"] for n in graph_data["nodes"]}
        assert "Architecture.md" in node_ids
        assert "Storage.md" in node_ids

        # GET /api/ledger
        res_ledger = client.get("/api/ledger")
        assert res_ledger.status_code == 200
        ledger_data = res_ledger.json()
        assert len(ledger_data) >= 3
        tools_logged = [e.get("tool_name") for e in ledger_data]
        assert "capture_thought" in tools_logged
        assert "propose_edit" in tools_logged
        assert "merge_branch" in tools_logged


class TestSmokeAsyncMcpClient:
    """Smoke test validating MCP protocol tool discovery and invocation via ClientSession."""

    @pytest.mark.anyio
    async def test_smoke_async_mcp_client_session(self, smoke_context: ServerContext) -> None:
        """Verify full MCP ClientSession lifecycle over in-memory JSON-RPC streams."""
        async with client_session_for_context(smoke_context) as session:
            # 1. Tool discovery
            tools_res = await session.list_tools()
            tool_names = {t.name for t in tools_res.tools}
            assert "search_vault" in tool_names
            assert "get_note" in tool_names
            assert "get_graph_context" in tool_names
            assert "capture_thought" in tool_names
            assert "propose_edit" in tool_names
            assert "list_pending" in tool_names
            assert "session_log" in tool_names

            # 2. Call search_vault
            search_call = await session.call_tool(
                "search_vault", {"query": "Architecture", "top_k": 2}
            )
            assert not search_call.is_error
            assert search_call.content is not None
            results = _parse_list_results(search_call)
            assert isinstance(results, list)
            assert len(results) > 0
            assert "note_path" in results[0]

            # 3. Call capture_thought via MCP protocol
            thought_call = await session.call_tool(
                "capture_thought",
                {
                    "title": "Protocol Smoke Thought",
                    "content": "Verifying JSON-RPC client session invocation.",
                    "reasoning": "Smoke verification.",
                    "agent_id": "mcp_smoke_agent",
                    "session_id": "sess_protocol",
                },
            )
            assert not thought_call.is_error
            thought_data = _parse_dict_result(thought_call)
            assert thought_data["status"] == "staged"
            assert thought_data["branch"] == "agent/mcp_smoke_agent/sess_protocol"

            # 4. Call list_pending via MCP protocol
            pending_call = await session.call_tool("list_pending", {})
            assert not pending_call.is_error
            pending_data = _parse_list_results(pending_call)
            assert isinstance(pending_data, list)
            assert any(b["branch"] == "agent/mcp_smoke_agent/sess_protocol" for b in pending_data)


class TestSmokeStaticAssetsAndSecurityHeaders:
    """Smoke test validating static asset serving and strict security headers."""

    def test_smoke_static_routes_and_headers(self, smoke_context: ServerContext) -> None:
        """Verify UI routes inject strict Content-Security-Policy and security headers."""
        app = create_ui_app(context=smoke_context)
        client = TestClient(app, raise_server_exceptions=True)

        routes_to_test = [
            ("/", 200),
            ("/privacy", 200),
            ("/terms", 200),
            ("/ai-security", 200),
            ("/api/status", 200),
        ]

        for path, expected_status in routes_to_test:
            res = client.get(path)
            assert res.status_code == expected_status, f"Route {path} returned {res.status_code}"

            # Strict security headers check
            headers_lower = {k.lower(): v for k, v in res.headers.items()}
            assert "content-security-policy" in headers_lower
            csp = headers_lower["content-security-policy"]
            assert "default-src 'self'" in csp
            assert "frame-ancestors 'none'" in csp

            assert headers_lower.get("x-content-type-options") == "nosniff"
            assert headers_lower.get("x-frame-options") == "DENY"
            assert headers_lower.get("referrer-policy") == "no-referrer"
