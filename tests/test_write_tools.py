"""
Integration and unit tests for Synapse write-oriented MCP tools:
- `capture_thought`
- `propose_edit`
- `NoteProposer` (and aliases `Proposer`, `ThoughtProposer`, `EditProposer`)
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
from synapse.indexer.frontmatter import parse_frontmatter
from synapse.server import ServerContext
from synapse.tools import (
    CaptureThoughtParams,
    CaptureThoughtResult,
    NoteNotFoundError,
    PatchToolError,
    PathTraversalError,
    ProposeEditParams,
    ProposeEditResult,
    VaultGitError,
    capture_thought,
    execute_capture_thought,
    execute_propose_edit,
    propose_edit,
    register_write_tools,
    set_current_context,
)
from synapse.write import (
    EditProposer,
    GitWorktreeManager,
    NoteProposer,
    PatchError,
    PatchFormatError,
    Proposer,
    TargetNotFoundError,
    ThoughtProposer,
    VaultNotGitRepositoryError,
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
    """
    Fixture providing an initialized Git repository Obsidian vault with initial notes.
    """
    vault = tmp_path / "vault"
    vault.mkdir()

    # Initialize Git repository
    repo = git.Repo.init(str(vault))

    # Configure committer identity
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test Committer")
        config.set_value("user", "email", "test@synapse.local")

    # Write initial notes
    alpha_file = vault / "Alpha.md"
    alpha_file.write_text(
        "---\n"
        "id: 2026-10-01-0900-alpha-note\n"
        "title: Alpha Note\n"
        "tags:\n"
        "  - project/synapse\n"
        "  - core\n"
        "status: reviewed\n"
        "custom_dataview: 42\n"
        "---\n"
        "# Alpha Note\n\n"
        "Alpha Note is the core engine for [[Beta]].\n"
        "It coordinates vector search and graph intelligence.\n",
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
        "Existing line to be modified.\n"
        "Tail of beta note.\n",
        encoding="utf-8",
    )

    (vault / "README.md").write_text("# Test Vault\n", encoding="utf-8")

    # Initial commit on default branch (main)
    repo.git.add(all=True)
    repo.index.commit("Initial commit on main")

    # Ensure branch name is main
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
            try:
                yield session
            finally:
                tg.cancel_scope.cancel()


# 1. MCP Tool Discovery and Protocol Verification


@pytest.mark.anyio
async def test_mcp_write_tools_discovery(server_context: ServerContext) -> None:
    """Verify write tools are registered and discoverable with expected parameter schemas."""
    async with client_session_for_context(server_context) as session:
        tools_res = await session.list_tools()
        tool_map = {t.name: t for t in tools_res.tools}

        assert "capture_thought" in tool_map
        assert "propose_edit" in tool_map

        # Check capture_thought schema
        ct = tool_map["capture_thought"]
        assert ct.description is not None
        assert "title" in ct.input_schema["properties"]
        assert "content" in ct.input_schema["properties"]
        assert "reasoning" in ct.input_schema["properties"]
        assert "tags" in ct.input_schema["properties"]
        assert "links" in ct.input_schema["properties"]
        assert "agent_id" in ct.input_schema["properties"]
        assert "session_id" in ct.input_schema["properties"]
        assert "folder" in ct.input_schema["properties"]

        # Check propose_edit schema
        pe = tool_map["propose_edit"]
        assert pe.description is not None
        assert "note_path" in pe.input_schema["properties"]
        assert "diff_or_patch" in pe.input_schema["properties"]
        assert "reasoning" in pe.input_schema["properties"]
        assert "agent_id" in pe.input_schema["properties"]
        assert "session_id" in pe.input_schema["properties"]


# 2. capture_thought Integration Tests


@pytest.mark.anyio
async def test_mcp_capture_thought_basic(server_context: ServerContext) -> None:
    """
    Verify capture_thought creates a valid new note on an isolated agent git branch,
    stages and commits in the shadow worktree, and leaves the primary vault untouched.
    """
    async with client_session_for_context(server_context) as session:
        res = await session.call_tool(
            "capture_thought",
            {
                "title": "Quantum Memory Architecture",
                "content": "Exploring quantum coherence in memory sidecars.",
                "reasoning": "Identified potential quantum speedup for associative search.",
                "tags": ["quantum", "research"],
                "links": ["Alpha", "Beta"],
                "agent_id": "agent-alpha",
                "session_id": "sess-001",
            },
        )
        assert not res.is_error
        data: dict[str, Any] = json.loads(res.content[0].text)  # type: ignore[union-attr]

        # Verify returned structure
        assert data["status"] == "staged"
        assert data["branch"] == "agent/agent-alpha/sess-001"
        assert "quantum-memory-architecture" in data["note_path"]
        assert len(data["commit_sha"]) == 40
        assert "Draft staged on agent branch awaiting review." in data["message"]
        assert "+# Quantum Memory Architecture" in data["diff_preview"]
        assert "+source_agent: agent-alpha" in data["diff_preview"]

        # CRITICAL GIT ISOLATION CHECKS:
        git_mgr = server_context.git_manager
        assert git_mgr is not None

        # 1. Primary repository working branch remains 'main'
        assert git_mgr.primary_repo.active_branch.name == "main"

        # 2. Primary vault working directory does NOT contain the new note file
        primary_note_file = server_context.vault_path / data["note_path"]
        assert not primary_note_file.exists()

        # 3. Shadow worktree DOES contain the new note file
        worktree_note_file = git_mgr.worktree_path / data["note_path"]
        assert worktree_note_file.is_file()

        # 4. Note content inside shadow worktree has complete provenance and sections
        content_on_disk = worktree_note_file.read_text(encoding="utf-8")
        parsed_meta, body = parse_frontmatter(content_on_disk)
        assert parsed_meta.source_agent == "agent-alpha"
        assert parsed_meta.source_session == "sess-001"
        assert parsed_meta.status == "draft"
        assert "quantum" in parsed_meta.tags
        assert "Alpha" in parsed_meta.links
        assert "Quantum Memory Architecture" in body
        assert "## Why (agent's reasoning)" in content_on_disk
        assert "Identified potential quantum speedup" in content_on_disk

        # 5. The session branch exists in the repository heads
        branch_names = [h.name for h in git_mgr.primary_repo.heads]
        assert "agent/agent-alpha/sess-001" in branch_names


@pytest.mark.anyio
async def test_mcp_capture_thought_subfolder(server_context: ServerContext) -> None:
    """Verify capture_thought correctly places note into specified subfolder."""
    async with client_session_for_context(server_context) as session:
        res = await session.call_tool(
            "capture_thought",
            {
                "title": "Subfolder Thought",
                "content": "Note in a nested folder.",
                "reasoning": "Organization.",
                "folder": "topics/deep/dive",
            },
        )
        assert not res.is_error
        data: dict[str, Any] = json.loads(res.content[0].text)  # type: ignore[union-attr]

        assert data["note_path"].startswith("topics/deep/dive/")
        assert data["note_path"].endswith(".md")

        git_mgr = server_context.git_manager
        assert git_mgr is not None
        worktree_file = git_mgr.worktree_path / data["note_path"]
        assert worktree_file.is_file()


@pytest.mark.anyio
async def test_mcp_capture_thought_path_traversal_rejection(
    server_context: ServerContext,
) -> None:
    """Verify capture_thought rejects directory traversal attempts in folder parameter."""
    attack_folders = [
        "../../outside",
        "../outside",
        "topics/../../outside",
        "/etc/forbidden",
        "C:\\Windows\\System32",
    ]

    async with client_session_for_context(server_context) as session:
        for bad_folder in attack_folders:
            res = await session.call_tool(
                "capture_thought",
                {
                    "title": "Malicious Note",
                    "content": "Escape attempt.",
                    "reasoning": "Test.",
                    "folder": bad_folder,
                },
            )
            assert res.is_error, f"Expected error for folder: {bad_folder}"
            error_text = res.content[0].text  # type: ignore[union-attr]
            assert "traversal" in error_text.lower() or "outside" in error_text.lower()


@pytest.mark.anyio
async def test_mcp_capture_thought_empty_title_rejection(
    server_context: ServerContext,
) -> None:
    """Verify capture_thought rejects blank or whitespace titles."""
    async with client_session_for_context(server_context) as session:
        res = await session.call_tool(
            "capture_thought",
            {
                "title": "   ",
                "content": "No title.",
                "reasoning": "Test.",
            },
        )
        assert res.is_error
        assert "cannot be empty" in res.content[0].text  # type: ignore[union-attr]


# 3. propose_edit Integration Tests


@pytest.mark.anyio
async def test_mcp_propose_edit_unified_diff(server_context: ServerContext) -> None:
    """
    Verify propose_edit applies a unified diff, updates provenance, stages on session branch,
    generates diff preview, and leaves the primary vault file completely untouched.
    """
    # Read original Alpha.md content from primary vault
    primary_alpha = server_context.vault_path / "Alpha.md"
    original_alpha_text = primary_alpha.read_text(encoding="utf-8")

    unified_diff_patch = (
        "--- a/Alpha.md\n"
        "+++ b/Alpha.md\n"
        "@@ -10,3 +10,4 @@\n"
        " Alpha Note is the core engine for [[Beta]].\n"
        " It coordinates vector search and graph intelligence.\n"
        "+Added line from agent edit via unified diff.\n"
    )

    async with client_session_for_context(server_context) as session:
        res = await session.call_tool(
            "propose_edit",
            {
                "note_path": "Alpha.md",
                "diff_or_patch": unified_diff_patch,
                "reasoning": "Enhanced Alpha description with new findings.",
                "agent_id": "editor-agent",
                "session_id": "sess-alpha-edit",
            },
        )
        assert not res.is_error
        data: dict[str, Any] = json.loads(res.content[0].text)  # type: ignore[union-attr]

        assert data["status"] == "staged"
        assert data["branch"] == "agent/editor-agent/sess-alpha-edit"
        assert data["note_path"] == "Alpha.md"
        assert len(data["commit_sha"]) == 40
        assert "+Added line from agent edit via unified diff." in data["diff_preview"]

        # CRITICAL GIT ISOLATION CHECKS:
        git_mgr = server_context.git_manager
        assert git_mgr is not None

        # 1. Primary vault file is 100% UNTOUCHED
        current_primary_text = primary_alpha.read_text(encoding="utf-8")
        assert current_primary_text == original_alpha_text

        # 2. Shadow worktree file HAS the patch and updated provenance
        worktree_alpha = git_mgr.worktree_path / "Alpha.md"
        assert worktree_alpha.is_file()
        wt_text = worktree_alpha.read_text(encoding="utf-8")
        assert "Added line from agent edit via unified diff." in wt_text

        # 3. Provenance merged, Dataview field preserved
        parsed_meta, _ = parse_frontmatter(wt_text)
        assert parsed_meta.source_agent == "editor-agent"
        assert parsed_meta.source_session == "sess-alpha-edit"
        assert parsed_meta.status == "draft"
        # Dataview property 'custom_dataview' preserved
        assert "custom_dataview: 42" in wt_text


@pytest.mark.anyio
async def test_mcp_propose_edit_search_replace_block(server_context: ServerContext) -> None:
    """Verify propose_edit applies search/replace block patch and leaves primary vault intact."""
    primary_beta = server_context.vault_path / "Beta.md"
    original_beta_text = primary_beta.read_text(encoding="utf-8")

    sr_patch = (
        "<<<<<<< SEARCH\n"
        "Existing line to be modified.\n"
        "=======\n"
        "Modified line replaced by agent block.\n"
        ">>>>>>> REPLACE\n"
    )

    async with client_session_for_context(server_context) as session:
        res = await session.call_tool(
            "propose_edit",
            {
                "note_path": "Beta.md",
                "diff_or_patch": sr_patch,
                "reasoning": "Updating outdated statement in Beta.",
                "agent_id": "block-agent",
                "session_id": "sess-beta-sr",
            },
        )
        assert not res.is_error
        data: dict[str, Any] = json.loads(res.content[0].text)  # type: ignore[union-attr]

        assert data["status"] == "staged"
        assert data["branch"] == "agent/block-agent/sess-beta-sr"
        assert "+Modified line replaced by agent block." in data["diff_preview"]

        # Primary vault intact
        assert primary_beta.read_text(encoding="utf-8") == original_beta_text

        # Shadow worktree updated
        git_mgr = server_context.git_manager
        assert git_mgr is not None
        wt_text = (git_mgr.worktree_path / "Beta.md").read_text(encoding="utf-8")
        assert "Modified line replaced by agent block." in wt_text
        assert "Existing line to be modified." not in wt_text


@pytest.mark.anyio
async def test_mcp_propose_edit_omitted_extension(server_context: ServerContext) -> None:
    """Verify propose_edit resolves target note even if .md extension is omitted."""
    sr_patch = (
        "<<<<<<< SEARCH\nTail of beta note.\n=======\nUpdated tail of beta note.\n>>>>>>> REPLACE\n"
    )

    async with client_session_for_context(server_context) as session:
        res = await session.call_tool(
            "propose_edit",
            {
                "note_path": "Beta",  # Extension omitted
                "diff_or_patch": sr_patch,
                "reasoning": "Testing extension resolution.",
            },
        )
        assert not res.is_error
        data: dict[str, Any] = json.loads(res.content[0].text)  # type: ignore[union-attr]
        assert data["note_path"] == "Beta.md"


@pytest.mark.anyio
async def test_mcp_propose_edit_sequential_edits_same_session(
    server_context: ServerContext,
) -> None:
    """
    Verify consecutive edits in the same session stack on top of each other,
    reading the base from the worktree and returning cumulative branch diffs.
    """
    patch1 = (
        "<<<<<<< SEARCH\n"
        "Alpha Note is the core engine for [[Beta]].\n"
        "=======\n"
        "Alpha Note is the prime engine for [[Beta]].\n"
        ">>>>>>> REPLACE\n"
    )

    patch2 = (
        "<<<<<<< SEARCH\n"
        "It coordinates vector search and graph intelligence.\n"
        "=======\n"
        "It coordinates dense vector search, BM25, and graph intelligence.\n"
        ">>>>>>> REPLACE\n"
    )

    async with client_session_for_context(server_context) as session:
        # First edit
        res1 = await session.call_tool(
            "propose_edit",
            {
                "note_path": "Alpha.md",
                "diff_or_patch": patch1,
                "reasoning": "Step 1 edit.",
                "agent_id": "sequential-agent",
                "session_id": "sess-stack",
            },
        )
        assert not res1.is_error

        # Second edit in the same session
        res2 = await session.call_tool(
            "propose_edit",
            {
                "note_path": "Alpha.md",
                "diff_or_patch": patch2,
                "reasoning": "Step 2 edit.",
                "agent_id": "sequential-agent",
                "session_id": "sess-stack",
            },
        )
        assert not res2.is_error
        data2: dict[str, Any] = json.loads(res2.content[0].text)  # type: ignore[union-attr]

        # Cumulative diff preview shows both changes
        assert "+Alpha Note is the prime engine for [[Beta]]." in data2["diff_preview"]
        assert "+It coordinates dense vector search, BM25" in data2["diff_preview"]


# 4. Error Cases Handling Tests


@pytest.mark.anyio
async def test_mcp_propose_edit_nonexistent_note(server_context: ServerContext) -> None:
    """Verify propose_edit fails cleanly when the requested note does not exist."""
    async with client_session_for_context(server_context) as session:
        res = await session.call_tool(
            "propose_edit",
            {
                "note_path": "GhostNote.md",
                "diff_or_patch": "diff --git ...",
                "reasoning": "Attempting edit on missing note.",
            },
        )
        assert res.is_error
        assert "does not exist" in res.content[0].text  # type: ignore[union-attr]


@pytest.mark.anyio
async def test_mcp_propose_edit_invalid_patch(server_context: ServerContext) -> None:
    """Verify propose_edit fails cleanly on malformed or non-matching patch."""
    async with client_session_for_context(server_context) as session:
        # Malformed patch syntax
        res_malformed = await session.call_tool(
            "propose_edit",
            {
                "note_path": "Alpha.md",
                "diff_or_patch": (
                    "This is completely random unstructured text without any diff markers."
                ),
                "reasoning": "Invalid patch test.",
            },
        )
        assert res_malformed.is_error

        # Non-matching search block
        res_nomatch = await session.call_tool(
            "propose_edit",
            {
                "note_path": "Alpha.md",
                "diff_or_patch": (
                    "<<<<<<< SEARCH\n"
                    "This text does not exist anywhere in Alpha.md at all!\n"
                    "=======\n"
                    "Replacement\n"
                    ">>>>>>> REPLACE\n"
                ),
                "reasoning": "Target not found test.",
            },
        )
        assert res_nomatch.is_error


@pytest.mark.anyio
async def test_mcp_propose_edit_path_traversal(server_context: ServerContext) -> None:
    """Verify propose_edit rejects path traversal attempts."""
    traversal_attacks = [
        "../../outside.md",
        "../outside.md",
        "/etc/passwd",
        "topics/../../outside.md",
    ]

    async with client_session_for_context(server_context) as session:
        for attack in traversal_attacks:
            res = await session.call_tool(
                "propose_edit",
                {
                    "note_path": attack,
                    "diff_or_patch": "<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n",
                    "reasoning": "Path traversal attack.",
                },
            )
            assert res.is_error, f"Expected error for attack: {attack}"
            assert "traversal" in res.content[0].text.lower()  # type: ignore[union-attr]


@pytest.mark.anyio
async def test_mcp_write_tools_non_git_vault_error(
    non_git_server_context: ServerContext,
) -> None:
    """Verify write tools report clean errors when vault is not a valid Git repository."""
    async with client_session_for_context(non_git_server_context) as session:
        # capture_thought on non-git vault
        res_capture = await session.call_tool(
            "capture_thought",
            {
                "title": "Non Git Note",
                "content": "Trying to write.",
                "reasoning": "No git repository initialized.",
            },
        )
        assert res_capture.is_error
        err_msg = res_capture.content[0].text.lower()  # type: ignore[union-attr]
        assert "git repository" in err_msg or "not a valid git" in err_msg

        # propose_edit on non-git vault
        diff_patch = "<<<<<<< SEARCH\nNo git here.\n=======\nWith git.\n>>>>>>> REPLACE\n"
        res_edit = await session.call_tool(
            "propose_edit",
            {
                "note_path": "Note.md",
                "diff_or_patch": diff_patch,
                "reasoning": "Test edit.",
            },
        )
        assert res_edit.is_error
        err_msg_edit = res_edit.content[0].text.lower()  # type: ignore[union-attr]
        assert "git repository" in err_msg_edit or "not a valid git" in err_msg_edit


# 5. Direct Python Function Invocations & NoteProposer Class Tests


def test_direct_write_tools_python_calls(server_context: ServerContext) -> None:
    """Verify direct Python invocation of capture_thought and propose_edit."""
    # Direct capture
    capture_res = capture_thought(
        title="Direct Python Thought",
        content="Testing direct Python invocation.",
        reasoning="Validation.",
        tags=["python", "direct"],
        context=server_context,
    )
    assert capture_res["status"] == "staged"
    assert "direct-python-thought" in capture_res["note_path"]

    # Direct edit
    patch = (
        "<<<<<<< SEARCH\n"
        "Testing direct Python invocation.\n"
        "=======\n"
        "Testing direct Python invocation updated.\n"
        ">>>>>>> REPLACE\n"
    )
    edit_res = propose_edit(
        note_path=capture_res["note_path"],
        diff_or_patch=patch,
        reasoning="Edit via direct call.",
        context=server_context,
    )
    assert edit_res["status"] == "staged"
    assert "+Testing direct Python invocation updated." in edit_res["diff_preview"]


def test_direct_exceptions_raised(server_context: ServerContext) -> None:
    """Verify appropriate exception types are raised during direct Python calls."""
    # Path traversal raises PathTraversalError
    with pytest.raises(PathTraversalError):
        capture_thought(
            title="Traversal",
            content="test",
            reasoning="test",
            folder="../../bad",
            context=server_context,
        )

    with pytest.raises(PathTraversalError):
        propose_edit(
            note_path="../../bad.md",
            diff_or_patch="...",
            reasoning="test",
            context=server_context,
        )

    # Note not found raises NoteNotFoundError
    with pytest.raises(NoteNotFoundError):
        propose_edit(
            note_path="NonExistentNote.md",
            diff_or_patch="...",
            reasoning="test",
            context=server_context,
        )

    # Invalid patch raises PatchError / PatchToolError
    with pytest.raises((PatchError, PatchToolError)):
        propose_edit(
            note_path="Alpha.md",
            diff_or_patch="Unparseable gibberish",
            reasoning="test",
            context=server_context,
        )


def test_note_proposer_aliases_and_direct_init(git_vault: Path) -> None:
    """Verify NoteProposer aliases and independent direct initialization."""
    # Test class aliases
    assert Proposer is NoteProposer
    assert ThoughtProposer is NoteProposer
    assert EditProposer is NoteProposer

    # Direct init with vault_path
    proposer = NoteProposer(vault_path=git_vault)
    assert isinstance(proposer.git_manager, GitWorktreeManager)
    assert proposer.vault_path == git_vault.resolve()

    # Direct capture via NoteProposer
    res = proposer.propose_capture(
        title="Proposer Direct Note",
        content="Created via NoteProposer directly.",
        reasoning="Testing direct class usage.",
        agent_id="class-agent",
        session_id="class-sess",
    )
    assert res["status"] == "staged"
    assert res["branch"] == "agent/class-agent/class-sess"

    # Validation: neither git_manager nor vault_path provided raises ValueError
    with pytest.raises(ValueError, match="Either git_manager or vault_path"):
        NoteProposer()

    # Cleanup
    proposer.git_manager.close()


def test_write_schemas_and_models() -> None:
    """Verify write tool parameter schemas and result models serialization."""
    params_cap = CaptureThoughtParams(
        title="Schema Title",
        content="Schema Body",
        reasoning="Schema Rationale",
        tags=["t1", "t2"],
        links=["Alpha"],
        agent_id="my-agent",
        session_id="my-sess",
        folder="deep/path",
    )
    dumped_cap = params_cap.model_dump()
    assert dumped_cap["title"] == "Schema Title"
    assert dumped_cap["agent_id"] == "my-agent"

    res_cap = CaptureThoughtResult(
        branch="agent/my-agent/my-sess",
        note_path="deep/path/note.md",
        commit_sha="a" * 40,
        diff_preview="+new line",
    )
    assert res_cap.status == "staged"
    assert res_cap.message == "Draft staged on agent branch awaiting review."

    params_edit = ProposeEditParams(
        note_path="Alpha.md",
        diff_or_patch="@@ -1 +1 @@",
        reasoning="Edit reason",
    )
    assert params_edit.agent_id == "agent"

    res_edit = ProposeEditResult(
        branch="agent/agent/default",
        note_path="Alpha.md",
        commit_sha="b" * 40,
        diff_preview="@@ ...",
    )
    assert res_edit.status == "staged"
    assert res_edit.message == "Edit staged on agent branch awaiting review."


def test_execute_functions_direct(server_context: ServerContext) -> None:
    """Verify execute_capture_thought and execute_propose_edit helper functions."""
    cap_data = execute_capture_thought(
        context=server_context,
        title="Execute Helper Note",
        content="Body from execute function.",
        reasoning="Testing execute_capture_thought directly.",
        agent_id="exec-agent",
        session_id="exec-sess",
    )
    assert cap_data["status"] == "staged"
    assert "execute-helper-note" in cap_data["note_path"]

    patch = (
        "<<<<<<< SEARCH\n"
        "Body from execute function.\n"
        "=======\n"
        "Updated body from execute function.\n"
        ">>>>>>> REPLACE\n"
    )
    edit_data = execute_propose_edit(
        context=server_context,
        note_path=cap_data["note_path"],
        diff_or_patch=patch,
        reasoning="Testing execute_propose_edit directly.",
        agent_id="exec-agent",
        session_id="exec-sess",
    )
    assert edit_data["status"] == "staged"
    assert "+Updated body from execute function." in edit_data["diff_preview"]


def test_register_write_tools_idempotent(server_context: ServerContext) -> None:
    """Verify register_write_tools can be safely called multiple times idempotently."""
    # First call was in ServerContext.__init__
    register_write_tools(server_context.mcp_server, server_context)
    # Re-call should be a no-op without duplicate tool errors
    register_write_tools(server_context.mcp_server, server_context)
    assert getattr(server_context.mcp_server, "_synapse_write_tools_registered", False) is True


def test_error_subclasses() -> None:
    """Verify error classes inherit from expected base exceptions."""
    assert issubclass(VaultGitError, VaultNotGitRepositoryError)
    assert issubclass(PatchToolError, PatchError)
    assert issubclass(PatchFormatError, PatchError)
    assert issubclass(TargetNotFoundError, PatchError)
