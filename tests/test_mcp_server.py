"""Integration tests for FastMCP server core, lifecycle, stdio transport, and CLI runner."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from synapse.indexer.embedder import LocalEmbedder
from synapse.server import (
    ServerContext,
    build_parser,
    create_mcp_server,
    parse_args,
    setup_logging,
    setup_signal_handlers,
)


def deterministic_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic embedding generator producing 384-dimensional vectors for fast testing."""
    return [[0.05] * 384 for _ in texts]


@pytest.fixture
def mock_embedder() -> LocalEmbedder:
    """Fixture providing a mock embedder with zero network overhead."""
    return LocalEmbedder(embed_fn=deterministic_embed_fn)


@pytest.fixture
def test_vault(tmp_path: Path) -> Path:
    """Fixture providing a sample Obsidian vault directory structure."""
    vault = tmp_path / "vault"
    vault.mkdir()

    (vault / "Alpha.md").write_text(
        "---\ntitle: Alpha Note\ntags:\n  - project/synapse\nstatus: reviewed\n---\n"
        "# Alpha Note\n\nThis is alpha note referencing [[Beta]] and [[Gamma]].\n",
        encoding="utf-8",
    )
    (vault / "Beta.md").write_text(
        "---\ntitle: Beta Note\ntags:\n  - backend\nstatus: draft\n---\n"
        "# Beta Note\n\nBeta connects to [[Alpha]].\n",
        encoding="utf-8",
    )
    return vault


def test_server_context_initialization(
    mock_embedder: LocalEmbedder, test_vault: Path, tmp_path: Path
) -> None:
    """Verify ServerContext initializes database stores, indexes vault, and populates BM25."""
    db_dir = tmp_path / "db"
    context = ServerContext(
        vault_path=test_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )

    assert not context.is_running
    context.initialize(start_watcher=False)

    assert context.is_running
    assert context.vector_store.count() > 0
    assert context.graph_store.get_node("Alpha.md") is not None
    assert context.graph_store.get_node("Beta.md") is not None
    assert context.bm25_index.count() == context.vector_store.count()

    context.shutdown()
    assert not context.is_running


def test_server_context_sync_context_manager(
    mock_embedder: LocalEmbedder, test_vault: Path, tmp_path: Path
) -> None:
    """Verify ServerContext works as a synchronous context manager."""
    db_dir = tmp_path / "db"
    with ServerContext(
        vault_path=test_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    ) as ctx:
        assert ctx.is_running
        assert ctx.vector_store.count() > 0

    assert not ctx.is_running


@pytest.mark.anyio
async def test_server_context_async_context_manager(
    mock_embedder: LocalEmbedder, test_vault: Path, tmp_path: Path
) -> None:
    """Verify ServerContext works as an asynchronous context manager."""
    db_dir = tmp_path / "db"
    async with ServerContext(
        vault_path=test_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    ) as ctx:
        assert ctx.is_running
        assert ctx.vector_store.count() > 0

    assert not ctx.is_running


def test_server_context_shutdown_lifecycle(
    mock_embedder: LocalEmbedder, test_vault: Path, tmp_path: Path
) -> None:
    """Verify graceful shutdown stops watcher, flushes state, and is idempotent."""
    db_dir = tmp_path / "db"
    context = ServerContext(
        vault_path=test_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    context.initialize(start_watcher=True)
    assert context.is_running
    assert context.watcher is not None
    assert context.watcher.is_running

    # First shutdown
    context.shutdown()
    assert not context.is_running
    assert context.watcher is None

    # Verify idempotency (repeated shutdown must not error)
    context.shutdown()
    assert not context.is_running


def test_cli_argument_parsing_defaults() -> None:
    """Verify default CLI arguments when no options or subcommands are provided."""
    args = parse_args([])
    assert args.command == "serve"
    assert args.transport == "stdio"
    assert args.watch is True
    assert args.reindex is False
    assert args.vault_path is None
    assert args.host is None
    assert args.port is None
    assert args.log_level == "INFO"


def test_cli_argument_parsing_explicit_serve() -> None:
    """Verify CLI argument parsing with explicit 'serve' subcommand and options."""
    args = parse_args(
        [
            "serve",
            "--transport",
            "stdio",
            "--vault-path",
            "/tmp/vault",
            "--no-watch",
            "--reindex",
            "--log-level",
            "DEBUG",
        ]
    )
    assert args.command == "serve"
    assert args.transport == "stdio"
    assert args.vault_path == "/tmp/vault"
    assert args.watch is False
    assert args.reindex is True
    assert args.log_level == "DEBUG"


def test_cli_argument_parsing_flag_first_defaults_to_serve() -> None:
    """Verify CLI parses flags directly without explicit 'serve' subcommand."""
    args = parse_args(["--transport", "sse", "--host", "0.0.0.0", "--port", "9999"])
    assert args.command == "serve"
    assert args.transport == "sse"
    assert args.host == "0.0.0.0"
    assert args.port == 9999


def test_cli_argument_parsing_database_dir_and_config() -> None:
    """Verify database directory and config path arguments."""
    args = parse_args(
        [
            "serve",
            "--config",
            "custom.yaml",
            "--database-dir",
            "/tmp/synapse_db",
            "--log-file",
            "/tmp/synapse.log",
        ]
    )
    assert args.config_path == "custom.yaml"
    assert args.database_dir == "/tmp/synapse_db"
    assert args.log_file == "/tmp/synapse.log"


def test_stdout_cleanliness(capsys: pytest.CaptureFixture[str]) -> None:
    """
    Verify application logging does NOT write to sys.stdout.

    Strict stdout cleanliness is mandatory for MCP JSON-RPC frame integrity.
    """
    setup_logging(log_level="DEBUG", log_to_stderr=True)
    test_logger = logging.getLogger("synapse.test_cleanliness")

    test_logger.debug("Debug diagnostic message")
    test_logger.info("Info diagnostic message")
    test_logger.warning("Warning diagnostic message")
    test_logger.error("Error diagnostic message")

    captured = capsys.readouterr()
    assert captured.out == "", f"stdout was polluted with: {captured.out!r}"
    assert "Info diagnostic message" in captured.err
    assert "Error diagnostic message" in captured.err


def test_log_file_logging(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify logging writes cleanly to specified log file without stdout contamination."""
    log_file = tmp_path / "test_synapse.log"
    setup_logging(log_level="INFO", log_file=log_file, log_to_stderr=False)

    test_logger = logging.getLogger("synapse.test_file")
    test_logger.info("File logger test line")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert log_file.is_file()
    content = log_file.read_text(encoding="utf-8")
    assert "File logger test line" in content


@pytest.mark.anyio
async def test_in_memory_mcp_client_handshake_and_tools(
    mock_embedder: LocalEmbedder, test_vault: Path, tmp_path: Path
) -> None:
    """
    Verify MCP client session handshake, capabilities negotiation, and tool execution
    using in-memory streams.
    """
    db_dir = tmp_path / "db"
    context = ServerContext(
        vault_path=test_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    context.initialize(start_watcher=False)

    # Lowlevel server from MCPServer
    lowlevel_srv = context.mcp_server._lowlevel_server

    # Set up in-memory bidirectional streams
    server_to_client_send, server_to_client_recv = anyio.create_memory_object_stream[Any](100)
    client_to_server_send, client_to_server_recv = anyio.create_memory_object_stream[Any](100)

    try:
        async with anyio.create_task_group() as tg:

            async def _run_server() -> None:
                await lowlevel_srv.run(
                    client_to_server_recv,
                    server_to_client_send,
                    lowlevel_srv.create_initialization_options(),
                    raise_exceptions=True,
                )

            tg.start_soon(_run_server)

            async with ClientSession(server_to_client_recv, client_to_server_send) as session:
                init_res = await session.initialize()

                # Verify handshake and capabilities
                assert init_res.server_info.name == "synapse"
                assert init_res.capabilities.tools is not None

                # Verify tool discovery
                tools_res = await session.list_tools()
                tool_names = [t.name for t in tools_res.tools]
                assert "ping" in tool_names
                assert "status" in tool_names

                # Verify tool call: ping
                ping_call = await session.call_tool("ping", {})
                assert ping_call.content[0].text == "pong"  # type: ignore[union-attr]

                # Verify tool call: status
                status_call = await session.call_tool("status", {})
                status_text = status_call.content[0].text  # type: ignore[union-attr]
                assert "synapse" in status_text
                assert "running" in status_text

                # Cancel server task group once client finishes
                tg.cancel_scope.cancel()
    finally:
        context.shutdown()


@pytest.mark.anyio
async def test_stdio_subprocess_handshake(tmp_path: Path) -> None:
    """Verify live MCP client connection over stdio transport subprocess."""
    vault = tmp_path / "subproc_vault"
    vault.mkdir()
    db = tmp_path / "subproc_db"
    db.mkdir()
    (vault / "Note.md").write_text("# Subproc Note\nHello\n", encoding="utf-8")

    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "synapse.server",
            "serve",
            "--transport",
            "stdio",
            "--vault-path",
            str(vault),
            "--database-dir",
            str(db),
            "--no-watch",
            "--log-level",
            "WARNING",
        ],
    )

    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_res = await session.initialize()
            assert init_res.server_info.name == "synapse"
            assert init_res.capabilities.tools is not None

            tools_res = await session.list_tools()
            tool_names = [t.name for t in tools_res.tools]
            assert "ping" in tool_names

            ping_res = await session.call_tool("ping", {})
            assert ping_res.content[0].text == "pong"  # type: ignore[union-attr]


def test_server_context_watcher_bm25_sync(
    mock_embedder: LocalEmbedder, test_vault: Path, tmp_path: Path
) -> None:
    """Verify filesystem watcher in ServerContext updates BM25 index on file changes."""
    db_dir = tmp_path / "db"
    context = ServerContext(
        vault_path=test_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    context.initialize(start_watcher=True)

    try:
        initial_count = context.bm25_index.count()

        # Add a new file to the vault
        new_note = test_vault / "LiveWatcherNote.md"
        new_note.write_text(
            "---\ntitle: Live Watcher Note\ntags:\n  - live\n---\n"
            "# Live Watcher Note\n\nReal-time sync test.\n",
            encoding="utf-8",
        )

        # Allow watchdog and debounce queue (500ms default) to complete
        time.sleep(0.7)

        assert context.bm25_index.count() > initial_count
        search_hits = context.bm25_index.search("Real-time")
        assert len(search_hits) > 0
        assert any(hit.note_path == "LiveWatcherNote.md" for hit in search_hits)
    finally:
        context.shutdown()


def test_signal_handlers_registration(
    mock_embedder: LocalEmbedder, test_vault: Path, tmp_path: Path
) -> None:
    """Verify setup_signal_handlers registers without exception."""
    db_dir = tmp_path / "db"
    context = ServerContext(
        vault_path=test_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    setup_signal_handlers(context)
    # Ensure build_parser is callable and valid
    parser = build_parser()
    assert parser.prog == "synapse"


def test_create_mcp_server_standalone() -> None:
    """Verify create_mcp_server initializes a standalone MCPServer instance."""
    srv = create_mcp_server()
    assert srv.name == "synapse"
