"""
Integration tests for Synapse meta MCP tools (list_pending, session_log) and automatic
audit logging.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import git
import pytest
from mcp.client.session import ClientSession

from synapse.indexer.embedder import LocalEmbedder
from synapse.server import ServerContext
from synapse.tools import (
    ListPendingParams,
    NoteNotFoundError,
    PendingBranchInfo,
    SessionLogParams,
    SessionLogResult,
    VaultGitError,
    capture_thought,
    get_graph_context,
    get_note,
    list_pending,
    propose_edit,
    search_vault,
    session_log,
    set_current_context,
)


def deterministic_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic 384-dimensional vector generator for fast, offline testing."""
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
        "  - backend\n"
        "status: reviewed\n"
        "---\n"
        "# Beta Note\n\n"
        "Beta Note implements backend services.\n"
        "Existing line to modify.\n",
        encoding="utf-8",
    )

    (vault / "README.md").write_text("# Test Vault\n", encoding="utf-8")

    repo.git.add(all=True)
    repo.index.commit("Initial commit on main")

    try:
        if repo.active_branch.name != "main":
            repo.git.branch("-M", "main")
    except Exception:
        pass

    repo.close()
    return vault


@pytest.fixture
def non_git_vault(tmp_path: Path) -> Path:
    """Fixture providing a vault directory that is NOT a git repository."""
    vault = tmp_path / "non_git_vault"
    vault.mkdir()
    (vault / "Note.md").write_text("# Plain Note\nNo git here.\n", encoding="utf-8")
    return vault


@pytest.fixture
def server_context(
    mock_embedder: LocalEmbedder, git_vault: Path, tmp_path: Path
) -> Iterator[ServerContext]:
    """Fixture providing an initialized ServerContext with a Git-enabled vault."""
    db_dir = tmp_path / "db"
    ctx = ServerContext(
        vault_path=git_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    ctx.initialize(start_watcher=False)
    set_current_context(ctx)
    yield ctx
    ctx.shutdown()


@pytest.fixture
def non_git_server_context(
    mock_embedder: LocalEmbedder, non_git_vault: Path, tmp_path: Path
) -> Iterator[ServerContext]:
    """Fixture providing an initialized ServerContext with a non-Git vault."""
    db_dir = tmp_path / "db_nongit"
    ctx = ServerContext(
        vault_path=non_git_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    ctx.initialize(start_watcher=False)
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
            yield session


# ==============================================================================
# Group 1: Tool Discovery and Schema Validation
# ==============================================================================


class TestToolDiscoveryAndSchema:
    """Verify tool discovery, metadata, and Pydantic schema validation."""

    @pytest.mark.asyncio
    async def test_meta_tools_registered_in_server(self, server_context: ServerContext) -> None:
        """Verify list_pending and session_log tools are discovered by MCP clients."""
        async with client_session_for_context(server_context) as session:
            tools_result = await session.list_tools()
            tool_names = [t.name for t in tools_result.tools]

            assert "list_pending" in tool_names
            assert "session_log" in tool_names
            assert "search_vault" in tool_names
            assert "capture_thought" in tool_names
            assert "propose_edit" in tool_names

    def test_list_pending_schema(self) -> None:
        """Verify ListPendingParams and PendingBranchInfo schemas."""
        params = ListPendingParams(agent_id="test_agent", session_id="test_sess")
        assert params.agent_id == "test_agent"
        assert params.session_id == "test_sess"

        empty_params = ListPendingParams()
        assert empty_params.agent_id is None
        assert empty_params.session_id is None

        info = PendingBranchInfo(
            branch="agent/a1/s1",
            agent_id="a1",
            session_id="s1",
            author="Agent 1 <a1@synapse.local>",
            timestamp="2026-10-02T12:00:00Z",
            commit_sha="a" * 40,
            commit_message="[capture] a1 @ 2026-10-02: test",
            modified_files=["Notes/Test.md"],
            diff_summary="1 file changed, 5 insertions(+)",
            files_changed=1,
            insertions=5,
            deletions=0,
        )
        data = info.model_dump()
        assert data["branch"] == "agent/a1/s1"
        assert data["files_changed"] == 1
        assert data["insertions"] == 5

    def test_session_log_schema(self) -> None:
        """Verify SessionLogParams and SessionLogResult schemas."""
        params = SessionLogParams(agent_id="a1", session_id="s1", limit=10)
        assert params.limit == 10

        res = SessionLogResult(
            summary_markdown="### Synapse Context Brief\n- None",
            recent_events=[{"tool_name": "search_vault"}],
        )
        assert "Brief" in res.summary_markdown
        assert len(res.recent_events) == 1


# ==============================================================================
# Group 2: list_pending Implementation Tests
# ==============================================================================


class TestListPending:
    """Verify list_pending enumerates unmerged branches with accurate diff statistics."""

    def test_list_pending_empty_when_no_agent_branches(self, server_context: ServerContext) -> None:
        """Verify list_pending returns empty list when no agent branches exist."""
        branches = list_pending(context=server_context)
        assert branches == []

    def test_list_pending_returns_staged_branches_with_diff_stats(
        self, server_context: ServerContext
    ) -> None:
        """Verify list_pending returns active agent branches with accurate diff stats."""
        # 1. Capture thought on branch 1
        capture_res = capture_thought(
            title="Design System Notes",
            content="# Design System\nHigh contrast Swiss system.\n",
            reasoning="Document design guidelines.",
            tags=["design", "ui"],
            agent_id="designer_1",
            session_id="session_10",
            context=server_context,
        )
        assert capture_res["status"] == "staged"

        # 2. Propose edit on branch 2
        patch = (
            "--- Beta.md\n"
            "+++ Beta.md\n"
            "@@ -8,3 +8,3 @@\n"
            " Beta Note implements backend services.\n"
            "-Existing line to modify.\n"
            "+Modified line with enhanced implementation.\n"
        )
        propose_res = propose_edit(
            note_path="Beta.md",
            diff_or_patch=patch,
            reasoning="Improve backend docs.",
            agent_id="developer_2",
            session_id="session_20",
            context=server_context,
        )
        assert propose_res["status"] == "staged"

        # 3. Query list_pending
        branches = list_pending(context=server_context)
        assert len(branches) == 2

        branch_names = [b["branch"] for b in branches]
        assert "agent/designer_1/session_10" in branch_names
        assert "agent/developer_2/session_20" in branch_names

        # Verify branch 1 details
        b1 = next(b for b in branches if b["branch"] == "agent/designer_1/session_10")
        assert b1["agent_id"] == "designer_1"
        assert b1["session_id"] == "session_10"
        assert "designer_1" in b1["author"]
        assert len(b1["commit_sha"]) == 40
        assert len(b1["modified_files"]) >= 1
        assert b1["files_changed"] >= 1
        assert b1["insertions"] > 0
        assert b1["deletions"] >= 0
        assert "insertions(+)" in b1["diff_summary"]

        # Verify branch 2 details
        b2 = next(b for b in branches if b["branch"] == "agent/developer_2/session_20")
        assert b2["agent_id"] == "developer_2"
        assert b2["session_id"] == "session_20"
        assert "Beta.md" in b2["modified_files"]
        assert b2["files_changed"] == 1
        assert b2["insertions"] >= 1
        assert b2["deletions"] >= 1

    def test_list_pending_filter_by_agent_id(self, server_context: ServerContext) -> None:
        """Verify list_pending filters branches by agent_id."""
        capture_thought(
            title="Note Agent A",
            content="Content A",
            reasoning="Reason A",
            agent_id="agent_alpha",
            session_id="sess_1",
            context=server_context,
        )
        capture_thought(
            title="Note Agent B",
            content="Content B",
            reasoning="Reason B",
            agent_id="agent_beta",
            session_id="sess_2",
            context=server_context,
        )

        # Filter by agent_alpha
        alpha_branches = list_pending(agent_id="agent_alpha", context=server_context)
        assert len(alpha_branches) == 1
        assert alpha_branches[0]["agent_id"] == "agent_alpha"

        # Filter by agent_beta
        beta_branches = list_pending(agent_id="agent_beta", context=server_context)
        assert len(beta_branches) == 1
        assert beta_branches[0]["agent_id"] == "agent_beta"

        # Non-matching agent
        empty_branches = list_pending(agent_id="nonexistent_agent", context=server_context)
        assert empty_branches == []

    def test_list_pending_filter_by_session_id(self, server_context: ServerContext) -> None:
        """Verify list_pending filters branches by session_id."""
        capture_thought(
            title="Session 100 Note",
            content="Content 100",
            reasoning="Reason 100",
            agent_id="agent_common",
            session_id="session_100",
            context=server_context,
        )
        capture_thought(
            title="Session 200 Note",
            content="Content 200",
            reasoning="Reason 200",
            agent_id="agent_common",
            session_id="session_200",
            context=server_context,
        )

        s100_branches = list_pending(session_id="session_100", context=server_context)
        assert len(s100_branches) == 1
        assert s100_branches[0]["session_id"] == "session_100"

        s200_branches = list_pending(session_id="session_200", context=server_context)
        assert len(s200_branches) == 1
        assert s200_branches[0]["session_id"] == "session_200"

    def test_list_pending_filter_by_agent_and_session(self, server_context: ServerContext) -> None:
        """Verify list_pending filters by both agent_id and session_id simultaneously."""
        capture_thought(
            title="Specific Target",
            content="Target Content",
            reasoning="Target Reason",
            agent_id="agent_target",
            session_id="session_target",
            context=server_context,
        )
        capture_thought(
            title="Other Target",
            content="Other Content",
            reasoning="Other Reason",
            agent_id="agent_target",
            session_id="session_other",
            context=server_context,
        )

        match = list_pending(
            agent_id="agent_target", session_id="session_target", context=server_context
        )
        assert len(match) == 1
        assert match[0]["agent_id"] == "agent_target"
        assert match[0]["session_id"] == "session_target"

    def test_list_pending_ignores_merged_branches(self, server_context: ServerContext) -> None:
        """Verify branches merged into the default branch are excluded from list_pending."""
        capture_thought(
            title="Temporary Thought",
            content="Will be merged.",
            reasoning="Testing merge exclusion.",
            agent_id="merger_agent",
            session_id="merge_session",
            context=server_context,
        )

        # Before merge: 1 pending branch
        branches_before = list_pending(context=server_context)
        assert len(branches_before) == 1

        # Simulate merge into main branch
        git_mgr = server_context.get_git_manager()
        primary_repo = git_mgr.primary_repo
        primary_repo.git.merge("agent/merger_agent/merge_session")

        # After merge: 0 pending branches
        branches_after = list_pending(context=server_context)
        assert branches_after == []

    def test_list_pending_ignores_branches_outside_agent_namespace(
        self, server_context: ServerContext
    ) -> None:
        """Verify non-agent branches are ignored by list_pending."""
        git_mgr = server_context.get_git_manager()
        git_mgr.primary_repo.git.checkout("-b", "features/awesome-ui")
        dummy_file = server_context.vault_path / "Dummy.md"
        dummy_file.write_text("# Dummy\n", encoding="utf-8")
        git_mgr.primary_repo.git.add("Dummy.md")
        git_mgr.primary_repo.index.commit("Add dummy on feature branch")
        git_mgr.primary_repo.git.checkout("main")

        branches = list_pending(context=server_context)
        assert branches == []

    def test_list_pending_non_git_vault(self, non_git_server_context: ServerContext) -> None:
        """Verify calling list_pending on a non-git vault raises VaultGitError."""
        with pytest.raises(VaultGitError):
            list_pending(context=non_git_server_context)

    def test_list_pending_empty_mock_vault_with_zero_commits(self, tmp_path: Path) -> None:
        """Verify calling list_pending on a Git repository with zero commits returns empty list."""
        empty_vault = tmp_path / "empty_repo"
        empty_vault.mkdir()
        repo = git.Repo.init(str(empty_vault))
        repo.close()

        ctx = ServerContext(vault_path=empty_vault, database_dir=tmp_path / "db_empty")
        ctx.initialize(start_watcher=False)
        try:
            res = list_pending(context=ctx)
            assert res == []
        finally:
            ctx.shutdown()


# ==============================================================================
# Group 3: session_log Implementation Tests
# ==============================================================================


class TestSessionLog:
    """Verify session_log returns both high-level summary and granular event history."""

    def test_session_log_empty_ledger(self, server_context: ServerContext) -> None:
        """Verify session_log on an empty ledger returns formatted brief and empty events."""
        server_context.ledger.clear()
        res = session_log(context=server_context)

        assert "summary_markdown" in res
        assert "recent_events" in res
        assert "Synapse Context Brief" in res["summary_markdown"]
        # Note: the call to session_log itself is logged after execution,
        # so initial recent_events is empty
        assert isinstance(res["recent_events"], list)

    def test_session_log_with_events(self, server_context: ServerContext) -> None:
        """Verify session_log returns summary overview and granular event records."""
        server_context.ledger.clear()

        # Perform operations
        search_vault(query="Alpha", context=server_context)
        get_note(note_path="Alpha.md", context=server_context)
        capture_thought(
            title="Session Log Note",
            content="Testing session log.",
            reasoning="Validation.",
            agent_id="agent_logger",
            session_id="sess_log",
            context=server_context,
        )

        res = session_log(context=server_context)
        assert "summary_markdown" in res
        assert "recent_events" in res

        # High-level brief verification
        brief = res["summary_markdown"]
        assert "Recently Read Notes" in brief or "Synapse Context Brief" in brief

        # Granular events verification
        events = res["recent_events"]
        assert len(events) >= 3

        tool_names = [e["tool_name"] for e in events]
        assert "search_vault" in tool_names
        assert "get_note" in tool_names
        assert "capture_thought" in tool_names

        # Check event structure
        first_event = events[0]
        assert "event_id" in first_event
        assert "timestamp" in first_event
        assert "tool_name" in first_event
        assert "parameters" in first_event
        assert "result_summary" in first_event

    def test_session_log_limit_parameter(self, server_context: ServerContext) -> None:
        """Verify limit parameter bounds the number of returned recent events."""
        server_context.ledger.clear()

        for i in range(12):
            search_vault(query=f"query {i}", context=server_context)

        res = session_log(limit=5, context=server_context)
        assert len(res["recent_events"]) == 5

    def test_session_log_filter_by_agent_and_session(self, server_context: ServerContext) -> None:
        """Verify session_log filters events by agent_id and session_id."""
        server_context.ledger.clear()

        capture_thought(
            title="Note One",
            content="C1",
            reasoning="R1",
            agent_id="agent_1",
            session_id="session_1",
            context=server_context,
        )
        capture_thought(
            title="Note Two",
            content="C2",
            reasoning="R2",
            agent_id="agent_2",
            session_id="session_2",
            context=server_context,
        )

        # Filter by agent_1
        res_a1 = session_log(agent_id="agent_1", context=server_context)
        for ev in res_a1["recent_events"]:
            assert ev["agent_id"] == "agent_1"

        # Filter by session_2
        res_s2 = session_log(session_id="session_2", context=server_context)
        for ev in res_s2["recent_events"]:
            assert ev["session_id"] == "session_2"


# ==============================================================================
# Group 4: Automatic Audit Logging Middleware Tests
# ==============================================================================


class TestAutomaticAuditLogging:
    """Verify that every tool invocation automatically records an entry in the ledger."""

    def test_auto_audit_read_tools(self, server_context: ServerContext) -> None:
        """Verify search_vault, get_note, and get_graph_context record audit events."""
        server_context.ledger.clear()

        search_vault(query="Alpha", top_k=2, context=server_context)
        get_note(note_path="Alpha.md", context=server_context)
        get_graph_context(note_path="Alpha.md", depth=1, context=server_context)

        events = server_context.ledger.get_events()
        tool_names = [e.tool_name for e in events]

        assert "search_vault" in tool_names
        assert "get_note" in tool_names
        assert "get_graph_context" in tool_names

        # Verify search_vault audit record
        search_ev = next(e for e in events if e.tool_name == "search_vault")
        assert search_ev.parameters.get("query") == "Alpha"
        assert "Found" in search_ev.result_summary

        # Verify get_note audit record
        note_ev = next(e for e in events if e.tool_name == "get_note")
        assert note_ev.parameters.get("note_path") == "Alpha.md"
        assert "Read [[" in note_ev.result_summary

        # Verify get_graph_context audit record
        graph_ev = next(e for e in events if e.tool_name == "get_graph_context")
        assert graph_ev.parameters.get("note_path") == "Alpha.md"
        assert "Expanded graph" in graph_ev.result_summary

    def test_auto_audit_write_tools(self, server_context: ServerContext) -> None:
        """Verify capture_thought and propose_edit record audit events with diff previews."""
        server_context.ledger.clear()

        capture_thought(
            title="Audit Captured Thought",
            content="Body of thought",
            reasoning="Testing write audit.",
            agent_id="auditor_agent",
            session_id="audit_session",
            context=server_context,
        )

        patch = (
            "--- Beta.md\n"
            "+++ Beta.md\n"
            "@@ -8,3 +8,3 @@\n"
            " Beta Note implements backend services.\n"
            "-Existing line to modify.\n"
            "+Modified during audit test.\n"
        )
        propose_edit(
            note_path="Beta.md",
            diff_or_patch=patch,
            reasoning="Testing propose_edit audit.",
            agent_id="auditor_agent",
            session_id="audit_session",
            context=server_context,
        )

        events = server_context.ledger.get_events()
        tool_names = [e.tool_name for e in events]

        assert "capture_thought" in tool_names
        assert "propose_edit" in tool_names

        # Verify capture_thought event
        cap_ev = next(e for e in events if e.tool_name == "capture_thought")
        assert cap_ev.agent_id == "auditor_agent"
        assert cap_ev.session_id == "audit_session"
        assert "Created `" in cap_ev.result_summary
        assert cap_ev.diff_preview is not None
        assert "+++" in cap_ev.diff_preview

        # Verify propose_edit event
        edit_ev = next(e for e in events if e.tool_name == "propose_edit")
        assert edit_ev.agent_id == "auditor_agent"
        assert edit_ev.session_id == "audit_session"
        assert "Edited `" in edit_ev.result_summary
        assert edit_ev.diff_preview is not None
        assert "Modified during audit test." in edit_ev.diff_preview

    def test_auto_audit_meta_tools(self, server_context: ServerContext) -> None:
        """Verify list_pending and session_log invocations automatically record audit events."""
        server_context.ledger.clear()

        list_pending(context=server_context)
        session_log(context=server_context)

        events = server_context.ledger.get_events()
        tool_names = [e.tool_name for e in events]

        assert "list_pending" in tool_names
        assert "session_log" in tool_names

        lp_ev = next(e for e in events if e.tool_name == "list_pending")
        assert "Listed" in lp_ev.result_summary

        sl_ev = next(e for e in events if e.tool_name == "session_log")
        assert "Retrieved session log brief" in sl_ev.result_summary

    def test_auto_audit_error_recording(self, server_context: ServerContext) -> None:
        """Verify failed tool executions automatically append an error audit record."""
        server_context.ledger.clear()

        with pytest.raises(NoteNotFoundError):
            get_note(note_path="NonExistentNote12345.md", context=server_context)

        events = server_context.ledger.get_events()
        assert len(events) >= 1
        fail_ev = events[-1]
        assert fail_ev.tool_name == "get_note"
        assert "Error executing get_note" in fail_ev.result_summary

    @pytest.mark.asyncio
    async def test_auto_audit_mcp_client_session_invocations(
        self, server_context: ServerContext
    ) -> None:
        """Verify tool calls over MCP ClientSession automatically record audit events."""
        server_context.ledger.clear()

        async with client_session_for_context(server_context) as session:
            # 1. Call ping
            ping_res = await session.call_tool("ping", {})
            assert ping_res.content[0].text == "pong"

            # 2. Call status
            status_res = await session.call_tool("status", {})
            status_data = json.loads(status_res.content[0].text)
            assert status_data["name"] == "synapse"

            # 3. Call search_vault
            search_res = await session.call_tool("search_vault", {"query": "Alpha", "top_k": 2})
            search_items = json.loads(search_res.content[0].text)
            assert len(search_items) >= 1

            # 4. Call capture_thought
            cap_res = await session.call_tool(
                "capture_thought",
                {
                    "title": "MCP Client Thought",
                    "content": "Captured via ClientSession.",
                    "reasoning": "MCP test.",
                    "agent_id": "client_agent",
                    "session_id": "mcp_sess",
                },
            )
            cap_data = json.loads(cap_res.content[0].text)
            assert cap_data["status"] == "staged"

            # 5. Call list_pending
            lp_res = await session.call_tool("list_pending", {})
            lp_data = json.loads(lp_res.content[0].text)
            assert len(lp_data) >= 1

            # 6. Call session_log
            sl_res = await session.call_tool("session_log", {"limit": 10})
            sl_data = json.loads(sl_res.content[0].text)
            assert "summary_markdown" in sl_data

        # Verify all tools logged entries in ledger
        events = server_context.ledger.get_events()
        tool_names = [e.tool_name for e in events]

        assert "ping" in tool_names
        assert "status" in tool_names
        assert "search_vault" in tool_names
        assert "capture_thought" in tool_names
        assert "list_pending" in tool_names
        assert "session_log" in tool_names

    @pytest.mark.asyncio
    async def test_auto_audit_no_duplicate_records_for_mcp_calls(
        self, server_context: ServerContext
    ) -> None:
        """Verify calling a tool over MCP does not produce duplicate ledger events."""
        server_context.ledger.clear()

        async with client_session_for_context(server_context) as session:
            await session.call_tool("search_vault", {"query": "Beta", "top_k": 1})

        events = server_context.ledger.get_events()
        search_events = [e for e in events if e.tool_name == "search_vault"]
        # Exactly 1 event, not 2
        assert len(search_events) == 1
