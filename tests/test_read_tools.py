"""End-to-end and unit tests for Synapse read-oriented MCP tools."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.client.session import ClientSession

from synapse.indexer.embedder import LocalEmbedder
from synapse.server import ServerContext
from synapse.tools import (
    GetGraphContextParams,
    GetNoteParams,
    GraphContextResult,
    NoteContentResult,
    NoteNotFoundError,
    PathTraversalError,
    SearchResultItem,
    SearchVaultParams,
    execute_get_graph_context,
    execute_get_note,
    execute_search_vault,
    get_graph_context,
    get_note,
    register_read_tools,
    search_vault,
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
def populated_vault(tmp_path: Path) -> Path:
    """
    Fixture providing a fully populated Obsidian vault directory structure with
    interconnected notes, nested folders, frontmatter tags, and status metadata.

    Topology:
      - Alpha.md (tags: project/synapse, core) -> links to Beta, topics/Gamma
      - Beta.md (tags: backend, core) -> links to Alpha, Delta
      - topics/Gamma.md (tags: project/synapse, frontend) -> links to Alpha
      - Delta.md (tags: storage) -> no outgoing links
      - Superseded.md (status: superseded, tags: legacy) -> links to Alpha
    """
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "topics").mkdir()

    (vault / "Alpha.md").write_text(
        "---\n"
        "title: Alpha Note\n"
        "tags:\n"
        "  - project/synapse\n"
        "  - core\n"
        "status: reviewed\n"
        "---\n"
        "# Alpha Note\n\n"
        "Alpha Note is the core engine for [[Beta]] and [[topics/Gamma]].\n"
        "It coordinates vector search and graph intelligence.\n",
        encoding="utf-8",
    )

    (vault / "Beta.md").write_text(
        "---\n"
        "title: Beta Note\n"
        "tags:\n"
        "  - backend\n"
        "  - core\n"
        "status: draft\n"
        "---\n"
        "# Beta Note\n\n"
        "Beta Note implements backend services connecting to [[Alpha]] and [[Delta]].\n",
        encoding="utf-8",
    )

    (vault / "topics" / "Gamma.md").write_text(
        "---\n"
        "title: Gamma Note\n"
        "tags:\n"
        "  - project/synapse\n"
        "  - frontend\n"
        "status: draft\n"
        "---\n"
        "# Gamma Note\n\n"
        "Gamma Note describes the interface designed for [[Alpha]].\n",
        encoding="utf-8",
    )

    (vault / "Delta.md").write_text(
        "---\n"
        "title: Delta Note\n"
        "tags:\n"
        "  - storage\n"
        "status: reviewed\n"
        "---\n"
        "# Delta Note\n\n"
        "Delta Note handles persistence and storage tables.\n",
        encoding="utf-8",
    )

    (vault / "Superseded.md").write_text(
        "---\n"
        "title: Old Note\n"
        "tags:\n"
        "  - legacy\n"
        "status: superseded\n"
        "---\n"
        "# Old Note\n\n"
        "This note has been superseded by [[Alpha]].\n",
        encoding="utf-8",
    )

    return vault


@pytest.fixture
def server_context(
    mock_embedder: LocalEmbedder, populated_vault: Path, tmp_path: Path
) -> ServerContext:
    """Fixture providing an initialized ServerContext with indexed vault."""
    db_dir = tmp_path / "db"
    ctx = ServerContext(
        vault_path=populated_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    ctx.initialize(start_watcher=False)
    set_current_context(ctx)
    return ctx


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
    """Helper to extract list of dicts from CallToolResult."""
    if call_res.structured_content and "result" in call_res.structured_content:
        return list(call_res.structured_content["result"])
    if call_res.content:
        return [json.loads(c.text) for c in call_res.content]
    return []


# 1. MCP Tool Discovery and Protocol Tests


@pytest.mark.anyio
async def test_mcp_read_tools_discovery(server_context: ServerContext) -> None:
    """Verify all read tools are registered and discoverable with correct parameter schemas."""
    async with client_session_for_context(server_context) as session:
        tools_res = await session.list_tools()
        tool_map = {t.name: t for t in tools_res.tools}

        assert "search_vault" in tool_map
        assert "get_note" in tool_map
        assert "get_graph_context" in tool_map

        # Check search_vault schema
        sv = tool_map["search_vault"]
        assert sv.description is not None
        assert "query" in sv.input_schema["properties"]
        assert "top_k" in sv.input_schema["properties"]
        assert "tag_filter" in sv.input_schema["properties"]

        # Check get_note schema
        gn = tool_map["get_note"]
        assert gn.description is not None
        assert "note_path" in gn.input_schema["properties"]

        # Check get_graph_context schema
        gc = tool_map["get_graph_context"]
        assert gc.description is not None
        assert "note_path" in gc.input_schema["properties"]
        assert "depth" in gc.input_schema["properties"]


# 2. search_vault Tool Tests


@pytest.mark.anyio
async def test_mcp_search_vault_basic(server_context: ServerContext) -> None:
    """
    Verify search_vault returns structured result dicts with all required score breakdown keys.
    """
    async with client_session_for_context(server_context) as session:
        res = await session.call_tool("search_vault", {"query": "Alpha engine vector search"})
        assert not res.is_error
        results_data = _parse_list_results(res)
        assert len(results_data) > 0

        first = results_data[0]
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
        assert expected_keys.issubset(first.keys())
        assert first["note_path"] == "Alpha.md"
        assert isinstance(first["score"], float)
        assert first["score"] > 0.0
        assert first["status"] == "reviewed"


@pytest.mark.anyio
async def test_mcp_search_vault_top_k(server_context: ServerContext) -> None:
    """Verify search_vault respects the top_k parameter constraint."""
    async with client_session_for_context(server_context) as session:
        res = await session.call_tool("search_vault", {"query": "Note", "top_k": 2})
        assert not res.is_error
        results_data = _parse_list_results(res)
        assert len(results_data) <= 2


@pytest.mark.anyio
async def test_mcp_search_vault_tag_filtering(server_context: ServerContext) -> None:
    """Verify search_vault filters candidates by tag (case-insensitive and #-agnostic)."""
    async with client_session_for_context(server_context) as session:
        # Filter by 'backend' tag
        res_backend = await session.call_tool(
            "search_vault", {"query": "Note", "tag_filter": "backend"}
        )
        assert not res_backend.is_error
        data_backend = _parse_list_results(res_backend)
        assert len(data_backend) > 0
        assert all(item["note_path"] == "Beta.md" for item in data_backend)

        # Filter by '#project/synapse' with leading hash and uppercase
        res_hash = await session.call_tool(
            "search_vault", {"query": "Note", "tag_filter": "#PROJECT/SYNAPSE"}
        )
        assert not res_hash.is_error
        data_hash = _parse_list_results(res_hash)
        assert len(data_hash) > 0
        note_paths = {item["note_path"] for item in data_hash}
        assert note_paths.issubset({"Alpha.md", "topics/Gamma.md"})

        # Filter with non-existent tag
        res_none = await session.call_tool(
            "search_vault", {"query": "Note", "tag_filter": "non_existent_tag_xyz"}
        )
        assert not res_none.is_error
        data_none = _parse_list_results(res_none)
        assert data_none == []


# 3. get_note Tool Tests


@pytest.mark.anyio
async def test_mcp_get_note_success(server_context: ServerContext) -> None:
    """Verify get_note returns note path, title, frontmatter, body, and file mtime."""
    async with client_session_for_context(server_context) as session:
        res = await session.call_tool("get_note", {"note_path": "Alpha.md"})
        assert not res.is_error
        data: dict[str, Any] = json.loads(res.content[0].text)  # type: ignore[union-attr]

        assert data["path"] == "Alpha.md"
        assert data["title"] == "Alpha Note"
        assert isinstance(data["frontmatter"], dict)
        assert data["frontmatter"]["status"] == "reviewed"
        assert "project/synapse" in data["frontmatter"]["tags"]
        assert "Alpha Note is the core engine" in data["body"]
        assert isinstance(data["mtime"], float)
        assert data["mtime"] > 0


@pytest.mark.anyio
async def test_mcp_get_note_omitted_extension_and_subfolder(
    server_context: ServerContext,
) -> None:
    """Verify get_note resolves notes when .md is omitted and in subfolders."""
    async with client_session_for_context(server_context) as session:
        # Omitted extension
        res_no_ext = await session.call_tool("get_note", {"note_path": "Beta"})
        assert not res_no_ext.is_error
        data_no_ext: dict[str, Any] = json.loads(res_no_ext.content[0].text)  # type: ignore[union-attr]
        assert data_no_ext["path"] == "Beta.md"

        # Subfolder note
        res_sub = await session.call_tool("get_note", {"note_path": "topics/Gamma.md"})
        assert not res_sub.is_error
        data_sub: dict[str, Any] = json.loads(res_sub.content[0].text)  # type: ignore[union-attr]
        assert data_sub["path"] == "topics/Gamma.md"
        assert data_sub["title"] == "Gamma Note"


@pytest.mark.anyio
async def test_mcp_get_note_path_traversal_rejection(
    server_context: ServerContext, tmp_path: Path
) -> None:
    """Verify get_note rejects path traversal attacks targeting outside files."""
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("classified", encoding="utf-8")

    traversal_paths = [
        "../../outside_secret.txt",
        "../outside_secret.txt",
        "topics/../../outside_secret.txt",
        str(outside_file.resolve()),
        "/etc/passwd",
        "../../etc/passwd",
    ]

    async with client_session_for_context(server_context) as session:
        for attack_path in traversal_paths:
            res = await session.call_tool("get_note", {"note_path": attack_path})
            assert res.is_error, f"Expected error for path traversal: {attack_path}"
            assert "Path traversal" in res.content[0].text  # type: ignore[union-attr]


@pytest.mark.anyio
async def test_mcp_get_note_not_found(server_context: ServerContext) -> None:
    """Verify get_note returns clear error when note does not exist."""
    async with client_session_for_context(server_context) as session:
        res = await session.call_tool("get_note", {"note_path": "NonExistentNote.md"})
        assert res.is_error
        assert "does not exist in vault" in res.content[0].text  # type: ignore[union-attr]


# 4. get_graph_context Tool Tests


@pytest.mark.anyio
async def test_mcp_get_graph_context_depth_1(server_context: ServerContext) -> None:
    """
    Verify get_graph_context at depth=1 returns incoming, outgoing, shared tags,
    and adjacent summaries.
    """
    async with client_session_for_context(server_context) as session:
        res = await session.call_tool("get_graph_context", {"note_path": "Alpha.md", "depth": 1})
        assert not res.is_error
        data: dict[str, Any] = json.loads(res.content[0].text)  # type: ignore[union-attr]

        assert data["note_path"] == "Alpha.md"
        assert data["depth"] == 1

        # Outgoing links from Alpha: Beta and topics/Gamma
        outgoing_targets = {e["target_path"] for e in data["outgoing_wikilinks"]}
        assert "Beta.md" in outgoing_targets
        assert "topics/Gamma.md" in outgoing_targets

        # Incoming backlinks pointing to Alpha: Beta, topics/Gamma, and Superseded
        incoming_sources = {e["source_path"] for e in data["incoming_backlinks"]}
        assert "Beta.md" in incoming_sources
        assert "topics/Gamma.md" in incoming_sources
        assert "Superseded.md" in incoming_sources

        # Shared tag connections:
        # Alpha has tags 'project/synapse' (shared with topics/Gamma) and 'core' (shared with Beta)
        shared_tags = data["shared_tag_connections"]
        assert "core" in shared_tags
        assert "Beta.md" in shared_tags["core"]
        assert "project/synapse" in shared_tags
        assert "topics/Gamma.md" in shared_tags["project/synapse"]

        # Adjacent summaries
        adj_paths = {s["note_path"] for s in data["adjacent_note_summaries"]}
        assert "Beta.md" in adj_paths
        assert "topics/Gamma.md" in adj_paths
        assert "Superseded.md" in adj_paths
        # Delta is 2 hops away, should NOT be present at depth 1
        assert "Delta.md" not in adj_paths


@pytest.mark.anyio
async def test_mcp_get_graph_context_depth_2(server_context: ServerContext) -> None:
    """Verify get_graph_context at depth=2 expands to multi-hop connected notes."""
    async with client_session_for_context(server_context) as session:
        res = await session.call_tool("get_graph_context", {"note_path": "Alpha.md", "depth": 2})
        assert not res.is_error
        data: dict[str, Any] = json.loads(res.content[0].text)  # type: ignore[union-attr]

        adj_paths = {s["note_path"] for s in data["adjacent_note_summaries"]}
        # Delta is linked by Beta (2 hops from Alpha), must be discovered at depth 2
        assert "Delta.md" in adj_paths
        assert "Beta.md" in adj_paths
        assert "topics/Gamma.md" in adj_paths


@pytest.mark.anyio
async def test_mcp_get_graph_context_errors(server_context: ServerContext) -> None:
    """Verify get_graph_context handles path traversal and missing note errors."""
    async with client_session_for_context(server_context) as session:
        # Traversal attack
        res_trav = await session.call_tool(
            "get_graph_context", {"note_path": "../../secret.md", "depth": 1}
        )
        assert res_trav.is_error
        assert "Path traversal" in res_trav.content[0].text  # type: ignore[union-attr]

        # Non-existent note
        res_missing = await session.call_tool(
            "get_graph_context", {"note_path": "Ghost.md", "depth": 1}
        )
        assert res_missing.is_error
        assert "does not exist" in res_missing.content[0].text  # type: ignore[union-attr]


# 5. Direct Python Function Invocations & Pydantic Schema Validation Tests


def test_direct_search_vault_invocations(server_context: ServerContext) -> None:
    """Verify direct Python invocations of search_vault and execute_search_vault."""
    # Direct execution
    results = search_vault("Alpha engine", top_k=3, context=server_context)
    assert len(results) > 0
    assert results[0]["note_path"] == "Alpha.md"

    # With empty query
    assert search_vault("", context=server_context) == []
    assert search_vault("   ", context=server_context) == []
    assert search_vault("Alpha", top_k=0, context=server_context) == []

    # Using execute_search_vault helper directly with specific query
    exec_results = execute_search_vault(server_context, query="backend services", top_k=1)
    assert len(exec_results) == 1
    assert exec_results[0]["note_path"] == "Beta.md"


def test_direct_get_note_invocations(server_context: ServerContext) -> None:
    """Verify direct Python invocations of get_note with expected exception types."""
    note = get_note("Alpha.md", context=server_context)
    assert note["title"] == "Alpha Note"

    # Note not found raises NoteNotFoundError (which is a FileNotFoundError)
    with pytest.raises(FileNotFoundError):
        get_note("NonExistent.md", context=server_context)

    with pytest.raises(NoteNotFoundError):
        get_note("NonExistent.md", context=server_context)

    # Path traversal raises PathTraversalError (which is a ValueError)
    with pytest.raises(ValueError):
        get_note("../outside.md", context=server_context)

    with pytest.raises(PathTraversalError):
        get_note("../outside.md", context=server_context)

    # Empty path raises PathTraversalError
    with pytest.raises(PathTraversalError):
        execute_get_note(server_context, "")


def test_direct_get_graph_context_invocations(server_context: ServerContext) -> None:
    """Verify direct Python invocations of get_graph_context with expected results."""
    graph = get_graph_context("Alpha.md", depth=1, context=server_context)
    assert graph["note_path"] == "Alpha.md"
    assert len(graph["outgoing_wikilinks"]) >= 2
    assert len(graph["incoming_backlinks"]) >= 3

    # Missing note raises NoteNotFoundError
    with pytest.raises(NoteNotFoundError):
        get_graph_context("Missing.md", context=server_context)

    # Path traversal raises PathTraversalError
    with pytest.raises(PathTraversalError):
        execute_get_graph_context(server_context, "../../traversal.md")


def test_pydantic_schema_validation() -> None:
    """Verify Pydantic models validate input and output types properly."""
    # Search params
    p = SearchVaultParams(query="test query", top_k=10, tag_filter="#test")
    assert p.query == "test query"
    assert p.top_k == 10
    assert p.tag_filter == "#test"

    # Search item
    item = SearchResultItem(
        note_path="Notes/A.md",
        content_snippet="Test content",
        score=0.85,
        vector_score=0.9,
        bm25_score=0.8,
        graph_boost=0.1,
        status="reviewed",
    )
    assert item.note_path == "Notes/A.md"
    assert item.score == 0.85

    # Note params and content
    np = GetNoteParams(note_path="A.md")
    assert np.note_path == "A.md"
    n_res = NoteContentResult(
        path="A.md",
        title="Title",
        frontmatter={"status": "draft"},
        body="Body",
        mtime=12345.67,
    )
    assert n_res.path == "A.md"

    # Graph params and context
    gp = GetGraphContextParams(note_path="A.md", depth=2)
    assert gp.depth == 2
    gc_res = GraphContextResult(
        note_path="A.md",
        depth=1,
        incoming_backlinks=[],
        outgoing_wikilinks=[],
        outgoing_links=[],
        shared_tag_connections={"core": ["B.md"]},
        adjacent_note_summaries=[],
        nodes_count=2,
        edges_count=1,
    )
    assert gc_res.shared_tag_connections["core"] == ["B.md"]


def test_register_read_tools_idempotency(server_context: ServerContext) -> None:
    """Verify register_read_tools is idempotent and does not error on repeated calls."""
    srv = server_context.mcp_server
    # Repeated registrations must be safe and idempotent
    register_read_tools(srv, server_context)
    register_read_tools(srv, server_context)
    assert getattr(srv, "_synapse_read_tools_registered", False) is True
