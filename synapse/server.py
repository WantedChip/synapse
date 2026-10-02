"""
FastMCP server core, lifecycle manager, stdio transport, and CLI runner for Synapse.

Provides standard Model Context Protocol (MCP) server integration for Claude Desktop,
Claude Code, and external AI agents over stdio (JSON-RPC) or SSE transports.
Ensures zero stdout pollution to maintain strict JSON-RPC framing integrity.
"""

from __future__ import annotations

import argparse
import atexit
import importlib
import logging
import signal
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

    FastMCP = MCPServer
else:
    try:
        from mcp.server.mcpserver import MCPServer

        FastMCP = MCPServer
    except ImportError:
        try:
            _fastmcp_mod = importlib.import_module("mcp.server.fastmcp")
            MCPServer = _fastmcp_mod.FastMCP
            FastMCP = MCPServer
        except (ImportError, AttributeError):
            from mcp.server import MCPServer

            FastMCP = MCPServer

from synapse.config import SynapseConfig, load_config
from synapse.indexer.embedder import LocalEmbedder
from synapse.indexer.pipeline import IndexingPipeline
from synapse.indexer.watcher import VaultWatcher
from synapse.ledger import LedgerManager
from synapse.retrieval.bm25 import BM25Index
from synapse.storage.graph_store import SQLiteGraphStore
from synapse.storage.vector import LanceVectorStore
from synapse.write.git_manager import GitWorktreeManager, VaultNotGitRepositoryError

logger = logging.getLogger("synapse.server")

DEFAULT_LOG_FILE = Path.home() / ".synapse" / "synapse.log"


def setup_logging(
    log_level: str = "INFO",
    log_file: Path | str | None = None,
    log_to_stderr: bool = True,
) -> None:
    """
    Configure application logging to write strictly to sys.stderr and/or a log file.

    Guarantees that sys.stdout remains pristine and unpolluted by log messages,
    debug traces, or warnings, ensuring JSON-RPC frame integrity for MCP stdio transport.
    """
    root_logger = logging.getLogger()

    # Remove any pre-existing stdout/stderr handlers
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger.setLevel(numeric_level)

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if log_to_stderr:
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setFormatter(formatter)
        root_logger.addHandler(stderr_handler)

    if log_file:
        try:
            log_path = Path(log_file).expanduser().resolve()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except OSError as e:
            # Fall back to stderr if log file cannot be opened
            sys.stderr.write(f"Warning: Could not open log file '{log_file}': {e}\n")

    # Capture warnings from standard libraries so they are routed through logging
    logging.captureWarnings(True)


class ServerContext:
    """
    Application state and lifecycle coordinator for the Synapse MCP server.

    Coordinates configuration, embedded LanceDB vector store, SQLite graph store,
    local sentence-transformers embedder, BM25 lexical index, indexing pipeline,
    and filesystem watcher. Supports clean shutdown and dependency injection.
    """

    def __init__(
        self,
        config: SynapseConfig | None = None,
        vault_path: Path | str | None = None,
        config_path: Path | str | None = None,
        database_dir: Path | str | None = None,
        embedder: LocalEmbedder | None = None,
        vector_store: LanceVectorStore | None = None,
        graph_store: SQLiteGraphStore | None = None,
        bm25_index: BM25Index | None = None,
        pipeline: IndexingPipeline | None = None,
        watcher: VaultWatcher | None = None,
        git_manager: GitWorktreeManager | None = None,
        ledger: LedgerManager | None = None,
        mcp_server: MCPServer | None = None,
        **extra_config: Any,
    ) -> None:
        """
        Initialize ServerContext with dependency injection support.

        Args:
            config: Optional pre-loaded SynapseConfig instance.
            vault_path: Optional explicit vault directory path override.
            config_path: Optional path to synapse.yaml configuration file.
            database_dir: Optional explicit database directory override.
            embedder: Injected LocalEmbedder instance.
            vector_store: Injected LanceVectorStore instance.
            graph_store: Injected SQLiteGraphStore instance.
            bm25_index: Injected BM25Index instance.
            pipeline: Injected IndexingPipeline instance.
            watcher: Injected VaultWatcher instance.
            git_manager: Injected GitWorktreeManager instance.
            ledger: Injected LedgerManager instance.
            mcp_server: Injected MCPServer instance.
            extra_config: Additional configuration overrides passed to load_config.
        """
        if config is not None:
            self.config = config
        else:
            cfg_overrides: dict[str, Any] = {}
            if vault_path is not None:
                cfg_overrides["vault_path"] = Path(vault_path)
            if database_dir is not None:
                cfg_overrides["database_dir"] = Path(database_dir)
            cfg_overrides.update(extra_config)
            self.config = load_config(config_path=config_path, **cfg_overrides)

        self.vault_path: Path = self.config.vault_path.resolve()
        self.database_dir: Path = self.config.database_dir.resolve()
        self.database_dir.mkdir(parents=True, exist_ok=True)

        self.embedder: LocalEmbedder = embedder or LocalEmbedder(model_name=self.config.model_name)
        self.vector_store: LanceVectorStore = vector_store or LanceVectorStore(
            database_dir=self.database_dir
        )
        self.graph_store: SQLiteGraphStore = graph_store or SQLiteGraphStore(
            database_dir=self.database_dir
        )
        self.bm25_index: BM25Index = bm25_index or BM25Index()
        self.pipeline: IndexingPipeline = pipeline or IndexingPipeline(
            config=self.config,
            embedder=self.embedder,
            vector_store=self.vector_store,
            graph_store=self.graph_store,
        )
        self.watcher: VaultWatcher | None = watcher

        # Git worktree manager for write path and branch isolation
        self.git_manager: GitWorktreeManager | None
        if git_manager is not None:
            self.git_manager = git_manager
        else:
            try:
                self.git_manager = GitWorktreeManager(vault_path=self.vault_path)
            except VaultNotGitRepositoryError:
                self.git_manager = None

        # Append-only session ledger
        self.ledger: LedgerManager = ledger or LedgerManager(
            file_path=self.database_dir / "ledger.jsonl"
        )

        self._lock = threading.RLock()
        self.is_running: bool = False

        # Attach or construct MCPServer instance
        if mcp_server is not None:
            self.mcp_server = mcp_server
            cast(Any, self.mcp_server)._synapse_context = self
            from synapse.tools.definitions import (
                register_meta_tools,
                register_read_tools,
                register_write_tools,
            )
            from synapse.tools.interceptors import install_audit_interceptor

            register_read_tools(self.mcp_server, self)
            register_write_tools(self.mcp_server, self)
            register_meta_tools(self.mcp_server, self)
            install_audit_interceptor(self.mcp_server, self)
        else:
            self.mcp_server = create_mcp_server(self)

    def get_git_manager(self) -> GitWorktreeManager:
        """
        Return the active GitWorktreeManager or attempt to initialize one if git was created.

        Raises:
            VaultNotGitRepositoryError: If the target vault is not a valid git repository.
        """
        if self.git_manager is not None:
            return self.git_manager
        self.git_manager = GitWorktreeManager(vault_path=self.vault_path)
        return self.git_manager

    def get_context_brief(
        self,
        agent_id: str | None = None,
        session_id: str | None = None,
        window_hours: int = 24,
        max_events: int = 30,
    ) -> str:
        """
        Compile recent session ledger activity into a concise Markdown brief.

        Enables newly connected agents to immediately re-hydrate working context
        without cold starts.
        """
        from synapse.ledger.summarizer import generate_context_brief

        return generate_context_brief(
            agent_id=agent_id,
            session_id=session_id,
            window_hours=window_hours,
            max_events=max_events,
            ledger=self.ledger,
            git_manager=self.git_manager,
        )

    def _populate_bm25_from_vector_store(self) -> int:
        """Synchronize BM25 lexical index with all stored chunk records in LanceDB."""
        if self.vector_store.count() == 0:
            return 0
        raw_chunks = self.vector_store.table.search().to_list()
        added = self.bm25_index.add_chunks(raw_chunks)
        logger.info(f"Loaded {added} chunk records into BM25 lexical index.")
        return added

    def initialize(
        self,
        force_reindex: bool = False,
        start_watcher: bool = True,
    ) -> None:
        """
        Bootstrap the server context, indexing the vault and starting background services.

        Args:
            force_reindex: If True, reindexes all markdown notes regardless of cached hashes.
            start_watcher: If True, launches background filesystem watcher on the vault.
        """
        with self._lock:
            if self.is_running:
                logger.debug("ServerContext is already running.")
                return

            logger.info(f"Initializing Synapse ServerContext for vault: {self.vault_path}")

            # 1. Run bootstrap vault indexing
            try:
                summary = self.pipeline.index_all(force=force_reindex)
                logger.info(
                    f"Vault index complete: {summary.notes_processed} notes processed, "
                    f"{summary.chunks_created} chunks, {summary.edges_created} edges "
                    f"in {summary.duration:.2f}s."
                )
            except Exception as e:
                logger.error(f"Error during vault indexing: {e}", exc_info=True)

            # 2. Populate BM25 index with stored chunks
            try:
                self._populate_bm25_from_vector_store()
            except Exception as e:
                logger.error(f"Error populating BM25 index: {e}", exc_info=True)

            # 3. Start filesystem watcher if enabled
            if start_watcher and self.watcher is None:

                def _on_watcher_processed(rel_path: str, action: str) -> None:
                    try:
                        if action == "delete":
                            self.bm25_index.remove_note_chunks(rel_path)
                            logger.debug(f"Removed note from BM25 index: {rel_path}")
                        elif action == "index":
                            chunks = self.vector_store.get_by_note_path(rel_path)
                            self.bm25_index.add_chunks(chunks)
                            logger.debug(
                                f"Updated BM25 index for {rel_path} ({len(chunks)} chunks)"
                            )
                    except Exception as err:
                        logger.error(
                            f"Error during watcher BM25 sync for '{rel_path}': {err}",
                            exc_info=True,
                        )

                self.watcher = VaultWatcher(
                    vault_path=self.vault_path,
                    pipeline=self.pipeline,
                    ignored_folders=self.config.ignored_folders,
                    on_processed=_on_watcher_processed,
                )
                self.watcher.start()
                logger.info("Filesystem watcher started.")
            elif start_watcher and self.watcher is not None and not self.watcher.is_running:
                self.watcher.start()
                logger.info("Injected filesystem watcher started.")

            self.is_running = True

    def shutdown(self) -> None:
        """
        Gracefully stop background services, flush state, and close database handles.

        Ensures zero database corruption by stopping the watcher first, persisting
        pipeline indexing state, and closing SQLite connections.
        """
        with self._lock:
            if not self.is_running:
                return

            logger.info("Shutting down Synapse ServerContext...")

            if self.watcher is not None:
                try:
                    self.watcher.stop(flush=True)
                except Exception as e:
                    logger.warning(f"Error stopping filesystem watcher: {e}")
                self.watcher = None

            if self.pipeline is not None:
                try:
                    self.pipeline.save_state()
                except Exception as e:
                    logger.warning(f"Error saving pipeline state: {e}")

            if self.graph_store is not None:
                try:
                    self.graph_store.close()
                except Exception as e:
                    logger.warning(f"Error closing graph store: {e}")

            if self.git_manager is not None:
                try:
                    self.git_manager.close()
                except Exception as e:
                    logger.warning(f"Error closing git manager: {e}")

            self.is_running = False
            logger.info("Synapse ServerContext cleanly shut down.")

    def __enter__(self) -> ServerContext:
        self.initialize()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown()

    async def __aenter__(self) -> ServerContext:
        self.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown()


def create_mcp_server(context: ServerContext | None = None) -> MCPServer:
    """
    Create and configure the MCPServer instance named 'synapse'.

    Registers core connectivity and status tools, read MCP tools (search_vault,
    get_note, get_graph_context), and write MCP tools (capture_thought, propose_edit).
    """
    server = MCPServer(name="synapse")
    if context is not None:
        cast(Any, server)._synapse_context = context

    @server.tool(name="ping", description="Verify Synapse MCP server health and connection status.")
    def ping() -> str:
        """Verify Synapse MCP server health and connection status."""
        return "pong"

    @server.tool(name="status", description="Get Synapse server and index status information.")
    def status() -> dict[str, Any]:
        """Get Synapse server and index status information."""
        ctx = getattr(server, "_synapse_context", context)
        if ctx is None:
            return {
                "name": "synapse",
                "version": "0.1.0",
                "status": "ready",
            }
        return {
            "name": "synapse",
            "version": "0.1.0",
            "status": "running" if ctx.is_running else "initialized",
            "vault_path": str(ctx.vault_path),
            "vector_chunks_count": ctx.vector_store.count(),
            "bm25_chunks_count": ctx.bm25_index.count(),
            "watcher_running": ctx.watcher.is_running if ctx.watcher else False,
        }

    # Register read, write, and meta MCP tools
    from synapse.tools.definitions import (
        register_meta_tools,
        register_read_tools,
        register_write_tools,
    )
    from synapse.tools.interceptors import install_audit_interceptor

    register_read_tools(server, context)
    register_write_tools(server, context)
    register_meta_tools(server, context)
    install_audit_interceptor(server, context)

    return server


def setup_signal_handlers(context: ServerContext) -> None:
    """Register SIGINT and SIGTERM handlers to coordinate graceful server shutdown."""

    def handle_signal(sig: int, frame: Any) -> None:
        signame = signal.Signals(sig).name if hasattr(signal, "Signals") else str(sig)
        logger.info(f"Received signal {signame} ({sig}), terminating gracefully...")
        context.shutdown()
        sys.exit(0)

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, handle_signal)
            except (ValueError, OSError) as e:
                logger.debug(f"Could not register signal handler for {sig_name}: {e}")

    # Register atexit handler as additional safety net
    atexit.register(context.shutdown)


def run_server(
    transport: str = "stdio",
    context: ServerContext | None = None,
    vault_path: Path | str | None = None,
    config_path: Path | str | None = None,
    database_dir: Path | str | None = None,
    host: str | None = None,
    port: int | None = None,
    watch: bool = True,
    force_reindex: bool = False,
    log_file: Path | str | None = None,
    log_level: str = "INFO",
    **extra_config: Any,
) -> None:
    """
    Launch and serve the Synapse MCP server over the specified transport.

    Args:
        transport: MCP transport to use ('stdio' or 'sse').
        context: Optional pre-configured ServerContext instance.
        vault_path: Vault directory path override.
        config_path: Path to synapse.yaml configuration file.
        database_dir: Database storage directory override.
        host: Host address for SSE transport (defaults to config host).
        port: Port number for SSE transport (defaults to config port).
        watch: Whether to start the filesystem watcher.
        force_reindex: Force reindexing of all notes on startup.
        log_file: Path to destination log file.
        log_level: Logging verbosity ('DEBUG', 'INFO', 'WARNING', 'ERROR').
        extra_config: Additional configuration arguments.
    """
    effective_log_file = log_file or DEFAULT_LOG_FILE
    setup_logging(log_level=log_level, log_file=effective_log_file, log_to_stderr=True)

    if context is None:
        context = ServerContext(
            vault_path=vault_path,
            config_path=config_path,
            database_dir=database_dir,
            **extra_config,
        )

    context.initialize(force_reindex=force_reindex, start_watcher=watch)
    setup_signal_handlers(context)

    effective_host = host or context.config.host
    effective_port = port or context.config.port

    try:
        if transport == "stdio":
            logger.info("Starting Synapse MCP server on stdio transport...")
            context.mcp_server.run(transport="stdio")
        elif transport == "sse":
            logger.info(
                "Starting Synapse MCP server on SSE transport "
                f"({effective_host}:{effective_port})..."
            )
            context.mcp_server.run(transport="sse", host=effective_host, port=effective_port)
        else:
            raise ValueError(
                f"Unsupported transport '{transport}'. Valid options are 'stdio' and 'sse'."
            )
    finally:
        context.shutdown()


def build_parser() -> argparse.ArgumentParser:
    """Build command-line interface argument parser for Synapse MCP server."""
    parser = argparse.ArgumentParser(
        prog="synapse",
        description="Synapse: Git-Mediated Multi-Agent Memory Sidecar for Obsidian",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # 'serve' subcommand
    serve_parser = subparsers.add_parser("serve", help="Run the Synapse MCP server")
    serve_parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="MCP communication transport (default: stdio)",
    )
    serve_parser.add_argument(
        "--vault-path",
        type=str,
        default=None,
        help="Path to Obsidian vault directory",
    )
    serve_parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=None,
        help="Path to synapse.yaml configuration file",
    )
    serve_parser.add_argument(
        "--database-dir",
        "--db-dir",
        dest="database_dir",
        type=str,
        default=None,
        help="Path to local database storage directory (default: ~/.synapse)",
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host address for SSE transport (default: 127.0.0.1)",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port number for SSE transport (default: 8765)",
    )
    serve_parser.add_argument(
        "--watch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable real-time vault filesystem watcher (default: --watch)",
    )
    serve_parser.add_argument(
        "--reindex",
        action="store_true",
        default=False,
        help="Force full reindexing of all notes on startup",
    )
    serve_parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to application log file (default: ~/.synapse/synapse.log)",
    )
    serve_parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity level (default: INFO)",
    )

    # 'ui' subcommand
    ui_parser = subparsers.add_parser("ui", help="Run the Synapse Web Cockpit and HTTP daemon")
    ui_parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address for HTTP daemon (default: 127.0.0.1)",
    )
    ui_parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port number for HTTP daemon (default: 8765)",
    )
    ui_parser.add_argument(
        "--vault-path",
        type=str,
        default=None,
        help="Path to Obsidian vault directory",
    )
    ui_parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=None,
        help="Path to synapse.yaml configuration file",
    )
    ui_parser.add_argument(
        "--database-dir",
        "--db-dir",
        dest="database_dir",
        type=str,
        default=None,
        help="Path to local database storage directory (default: ~/.synapse)",
    )
    ui_parser.add_argument(
        "--open",
        dest="open_browser",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Open default browser automatically (default: --open)",
    )
    ui_parser.add_argument(
        "--watch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable real-time vault filesystem watcher (default: --watch)",
    )
    ui_parser.add_argument(
        "--reindex",
        action="store_true",
        default=False,
        help="Force full reindexing of all notes on startup",
    )
    ui_parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to application log file (default: ~/.synapse/synapse.log)",
    )
    ui_parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity level (default: INFO)",
    )

    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """
    Parse command-line arguments, defaulting to 'serve' if no subcommand is supplied.

    Supports:
        synapse serve --transport stdio
        synapse --transport stdio
        synapse --vault-path /path/to/vault
        synapse ui --port 8765 --host 127.0.0.1
    """
    parser = build_parser()
    args_list = list(argv) if argv is not None else list(sys.argv[1:])

    # If invoked without subcommand or with options directly, insert 'serve'
    if not args_list:
        args_list.insert(0, "serve")
    elif args_list[0].startswith("-") and args_list[0] not in ("-h", "--help"):
        args_list.insert(0, "serve")

    return parser.parse_args(args_list)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Synapse MCP server."""
    args = parse_args(argv)

    if args.command == "serve":
        run_server(
            transport=args.transport,
            vault_path=args.vault_path,
            config_path=args.config_path,
            database_dir=args.database_dir,
            host=args.host,
            port=args.port,
            watch=args.watch,
            force_reindex=args.reindex,
            log_file=args.log_file,
            log_level=args.log_level,
        )
        return 0

    if args.command == "ui":
        from synapse.ui_server import run_ui_server

        run_ui_server(
            host=args.host,
            port=args.port,
            vault_path=args.vault_path,
            config_path=args.config_path,
            database_dir=args.database_dir,
            open_browser=args.open_browser,
            watch=args.watch,
            force_reindex=args.reindex,
            log_file=args.log_file,
            log_level=args.log_level,
        )
        return 0

    return 0


# Module-level default server instance
server: MCPServer = create_mcp_server()
mcp_server: MCPServer = server

__all__ = [
    "FastMCP",
    "MCPServer",
    "ServerContext",
    "build_parser",
    "create_mcp_server",
    "main",
    "mcp_server",
    "parse_args",
    "run_server",
    "server",
    "setup_logging",
    "setup_signal_handlers",
]

if __name__ == "__main__":
    sys.exit(main())
