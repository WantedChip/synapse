"""
Unified CLI Command Suite for Synapse.

Provides developer subcommands for:
    - serve: Starts FastMCP server over stdio or HTTP (--port, --host).
    - ui: Launches local Starlette web review cockpit on http://localhost:8765 and opens browser.
    - review: Interactive terminal diff review tool for side-by-side terminal inspection and merges.
    - reindex: Forces a complete reindex of the configured vault into LanceDB and SQLite.
    - decay: Runs decay scanner and prints formatted report of stale drafts and broken links.
    - purge: Purges all local indexes, LanceDB vectors, and SQLite cache files from ~/.synapse/.
    - ledger prune: Compresses and removes session ledger event records older than retention window.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from synapse.audit.decay import format_decay_report, scan_decay
from synapse.config import load_config
from synapse.indexer.embedder import LocalEmbedder
from synapse.ledger.session_log import LedgerManager
from synapse.server import ServerContext, run_server
from synapse.ui_server import (
    _extract_reasoning_and_diff,
    _get_pending_branches_info,
    _incremental_reindex,
)

logger = logging.getLogger("synapse.cli")


def purge_cache(
    database_dir: Path | str,
    vault_path: Path | str | None = None,
    include_ledger: bool = False,
) -> dict[str, Any]:
    """
    Purge local indexes, LanceDB vectors, and SQLite cache files from local storage.

    Honors GDPR erasure requests by deleting cached chunks, embeddings, graph nodes,
    and metadata while strictly guaranteeing that no vault markdown files are deleted.

    Args:
        database_dir: Target database directory (~/.synapse or configured directory).
        vault_path: Optional path to Obsidian vault (to clean .synapse cache within vault).
        include_ledger: If True, also deletes session ledger event records and archives.

    Returns:
        Dictionary summarizing purged files, directories, bytes freed, and safety status.
    """
    db_path = Path(database_dir).expanduser().resolve()
    v_path = Path(vault_path).expanduser().resolve() if vault_path else None

    purged_files: list[str] = []
    purged_dirs: list[str] = []
    bytes_freed: int = 0

    def _safe_remove_file(p: Path) -> None:
        nonlocal bytes_freed
        # Strict safety guard: Never delete any markdown notes
        if p.suffix.lower() in (".md", ".markdown"):
            logger.warning("SAFETY: Refusing to delete markdown file during purge: %s", p)
            return
        if not p.is_file():
            return
        try:
            sz = p.stat().st_size
            p.unlink()
            bytes_freed += sz
            purged_files.append(str(p))
        except OSError as e:
            logger.warning("Could not delete file %s during purge: %s", p, e)

    def _safe_remove_dir(p: Path) -> None:
        nonlocal bytes_freed
        if not p.is_dir():
            return
        # Strict safety guard: Check if directory contains markdown files
        has_md = any(p.glob("**/*.md")) or any(p.glob("**/*.markdown"))
        if has_md:
            logger.warning(
                "SAFETY: Directory %s contains markdown files; only deleting cache files inside", p
            )
            for sub in list(p.rglob("*")):
                if sub.is_file() and sub.suffix.lower() not in (".md", ".markdown"):
                    _safe_remove_file(sub)
            return

        try:
            for sub in p.rglob("*"):
                if sub.is_file():
                    bytes_freed += sub.stat().st_size
            shutil.rmtree(p)
            purged_dirs.append(str(p))
        except OSError as e:
            logger.warning("Could not delete directory %s during purge: %s", p, e)

    # 1. Clean files in database_dir
    if db_path.exists():
        # LanceDB vector store
        lance_dir = db_path / "lancedb"
        if lance_dir.exists():
            _safe_remove_dir(lance_dir)

        # SQLite graph store
        for pattern in ("graph.db*", "synapse.db*"):
            for gf in list(db_path.glob(pattern)):
                _safe_remove_file(gf)

        # Cache / state files
        for pattern in (
            "*.cache",
            "*.json",
            "hashes.json",
            "pipeline_state.json",
            "index_state.json",
        ):
            for cf in list(db_path.glob(pattern)):
                if cf.name in ("claude_desktop.json", "config.json"):
                    continue
                _safe_remove_file(cf)

        # Log files
        for lf in list(db_path.glob("synapse.log*")):
            _safe_remove_file(lf)

        # Ledger files if requested
        if include_ledger:
            for lf in list(db_path.glob("ledger*")):
                _safe_remove_file(lf)

    # 2. Clean cache files in vault_path/.synapse if present
    if v_path and v_path.exists() and (v_path / ".synapse").is_dir():
        v_synapse = (v_path / ".synapse").resolve()
        wt_dir = v_synapse / "worktree"
        if wt_dir.exists():
            _safe_remove_dir(wt_dir)

        v_lance = v_synapse / "lancedb"
        if v_lance.exists():
            _safe_remove_dir(v_lance)

        for gf in list(v_synapse.glob("graph.db*")):
            _safe_remove_file(gf)

        for pf in list(v_synapse.glob("*.json")):
            _safe_remove_file(pf)

    return {
        "database_dir": str(db_path),
        "purged_files": purged_files,
        "purged_dirs": purged_dirs,
        "bytes_freed": bytes_freed,
        "vault_markdown_untouched": True,
    }


def render_terminal_diff(
    diff_data: dict[str, Any],
    format_type: str = "side-by-side",
) -> None:
    """
    Render unified or side-by-side diff in the terminal using rich or fallback formatting.
    """
    reasoning = diff_data.get("reasoning", "")
    diff_text = diff_data.get("diff", "")
    hunks = diff_data.get("hunks", [])
    files = diff_data.get("files", [])

    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        from rich.syntax import Syntax
        from rich.table import Table

        console = Console()

        if reasoning:
            console.print(
                Panel(reasoning, title="[bold cyan]Agent Reasoning[/bold cyan]", border_style="dim")
            )

        if format_type == "side-by-side" and hunks:
            file_entries = files if files else [{"path": "Diff", "hunks": hunks}]
            for f_info in file_entries:
                f_path = f_info.get("path", "file")
                table = Table(
                    title=f"[bold]{f_path}[/bold]",
                    box=box.HORIZONTALS,
                    show_header=True,
                    header_style="bold magenta",
                    expand=True,
                )
                table.add_column("Old #", style="dim", width=6, justify="right")
                table.add_column("Original (Vault Main)", style="white")
                table.add_column("New #", style="dim", width=6, justify="right")
                table.add_column("Proposed (Agent Branch)", style="white")

                f_hunks = f_info.get("hunks", [])
                for h in f_hunks:
                    table.add_row(
                        "",
                        f"[dim cyan]{h.get('header', '')}[/dim cyan]",
                        "",
                        f"[dim cyan]{h.get('header', '')}[/dim cyan]",
                    )
                    old_cur = h.get("old_start", 1)
                    new_cur = h.get("new_start", 1)
                    lines = h.get("lines", [])

                    i = 0
                    while i < len(lines):
                        op, text = lines[i]["op"], lines[i]["text"]
                        if op == " ":
                            table.add_row(str(old_cur), text, str(new_cur), text)
                            old_cur += 1
                            new_cur += 1
                            i += 1
                        elif op == "-":
                            del_lines: list[tuple[int, str]] = []
                            while i < len(lines) and lines[i]["op"] == "-":
                                del_lines.append((old_cur, lines[i]["text"]))
                                old_cur += 1
                                i += 1
                            add_lines: list[tuple[int, str]] = []
                            while i < len(lines) and lines[i]["op"] == "+":
                                add_lines.append((new_cur, lines[i]["text"]))
                                new_cur += 1
                                i += 1
                            max_len = max(len(del_lines), len(add_lines))
                            for idx in range(max_len):
                                o_num = str(del_lines[idx][0]) if idx < len(del_lines) else ""
                                o_txt = (
                                    f"[red]- {del_lines[idx][1]}[/red]"
                                    if idx < len(del_lines)
                                    else ""
                                )
                                n_num = str(add_lines[idx][0]) if idx < len(add_lines) else ""
                                n_txt = (
                                    f"[green]+ {add_lines[idx][1]}[/green]"
                                    if idx < len(add_lines)
                                    else ""
                                )
                                table.add_row(o_num, o_txt, n_num, n_txt)
                        elif op == "+":
                            table.add_row("", "", str(new_cur), f"[green]+ {text}[/green]")
                            new_cur += 1
                            i += 1

                console.print(table)
        else:
            if diff_text:
                console.print(Syntax(diff_text, "diff", line_numbers=True))
            else:
                console.print("[dim]No diff text available.[/dim]")

    except ImportError:
        # Fallback without rich
        if reasoning:
            sys.stdout.write(f"\n--- Agent Reasoning ---\n{reasoning}\n------------------------\n")
        sys.stdout.write(diff_text + "\n" if diff_text else "(No diff content)\n")


def run_serve(args: argparse.Namespace) -> int:
    """Execute 'serve' subcommand starting the FastMCP server."""
    transport = "sse" if args.transport in ("sse", "http") else "stdio"
    run_server(
        transport=transport,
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


def run_ui(args: argparse.Namespace) -> int:
    """Execute 'ui' subcommand starting Starlette HTTP daemon and opening browser."""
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


def run_review(
    vault_path: Path | str | None = None,
    config_path: Path | str | None = None,
    database_dir: Path | str | None = None,
    branch: str | None = None,
    format_type: str = "side-by-side",
    merge_all: bool = False,
    reject_all: bool = False,
    non_interactive: bool = False,
    context: ServerContext | None = None,
    input_fn: Any | None = None,
    embedder: LocalEmbedder | None = None,
) -> int:
    """
    Execute 'review' subcommand for terminal diff review and fast-forward merges.
    """
    prompt_input = input_fn or input
    close_ctx_on_exit = False

    if context is None:
        context = ServerContext(
            vault_path=vault_path,
            config_path=config_path,
            database_dir=database_dir,
            embedder=embedder,
        )
        close_ctx_on_exit = True

    try:
        git_mgr = context.git_manager
        if git_mgr is None:
            try:
                git_mgr = context.get_git_manager()
            except Exception as e:
                sys.stderr.write(f"Error: Git repository unavailable in vault: {e}\n")
                return 1

        if not git_mgr.has_commits():
            sys.stdout.write("No commits in repository. Vault is in sync.\n")
            return 0

        pending_branches = _get_pending_branches_info(context)
        if branch:
            clean_b = branch.strip()
            pending_branches = [
                b
                for b in pending_branches
                if b["branch"] == clean_b or b["branch"].endswith(clean_b)
            ]
            if not pending_branches:
                sys.stdout.write(f"Branch '{branch}' not found in pending review queue.\n")
                return 1

        if not pending_branches:
            sys.stdout.write("No pending branches to review. Vault is in sync.\n")
            return 0

        primary_repo = git_mgr.primary_repo
        base_branch = git_mgr.get_default_branch()

        sys.stdout.write(
            f"\nFound {len(pending_branches)} pending branch(es) awaiting review.\n"
            + "=" * 60
            + "\n"
        )

        for item in pending_branches:
            b_name = item["branch"]
            sys.stdout.write(f"\n[Branch] {b_name}\n")
            sys.stdout.write(f"  Agent: {item['agent_id']} | Session: {item['session_id']}\n")
            sys.stdout.write(f"  Author: {item['author']} | Date: {item['timestamp']}\n")
            sys.stdout.write(f"  Commit: {item['commit_sha'][:8]} — {item['commit_message']}\n")
            sys.stdout.write(f"  Diff Summary: {item['diff_summary']}\n")

            diff_data = _extract_reasoning_and_diff(primary_repo, b_name, base_branch)
            render_terminal_diff(diff_data, format_type=format_type)

            if merge_all:
                try:
                    prev_head = str(primary_repo.head.commit.hexsha)
                    primary_repo.git.merge("--ff-only", b_name)
                    new_head = str(primary_repo.head.commit.hexsha)
                    if prev_head != new_head:
                        changed_names = primary_repo.git.diff(
                            "--name-only", prev_head, new_head
                        ).splitlines()
                        changed_files = [f.strip() for f in changed_names if f.strip()]
                    else:
                        changed_files = []
                    _incremental_reindex(context, changed_files)
                    context.ledger.record(
                        agent_id=item["agent_id"],
                        session_id=item["session_id"],
                        tool_name="merge_branch",
                        parameters={"branch": b_name, "strategy": "ff-only"},
                        result_summary=(
                            f"Fast-forward merged '{b_name}' ({len(changed_files)} files changed)"
                        ),
                    )
                    sys.stdout.write(f"✓ Fast-forward merged '{b_name}' successfully.\n")
                except Exception as err:
                    sys.stderr.write(f"⚠ Merge failed for '{b_name}': {err}\n")
            elif reject_all:
                try:
                    wt_repo = git_mgr.ensure_worktree()
                    if not wt_repo.head.is_detached and wt_repo.active_branch.name == b_name:
                        wt_repo.git.checkout("--detach")
                except Exception:
                    pass
                primary_repo.git.branch("-D", b_name)
                context.ledger.record(
                    agent_id=item["agent_id"],
                    session_id=item["session_id"],
                    tool_name="reject_branch",
                    parameters={"branch": b_name},
                    result_summary=f"Rejected and deleted branch '{b_name}'",
                )
                sys.stdout.write(f"✗ Rejected and deleted branch '{b_name}'.\n")
            elif non_interactive:
                continue
            else:
                while True:
                    try:
                        choice = (
                            prompt_input(
                                f"\nAction for '{b_name}' [[a]ccept / [r]eject / [s]kip / [q]uit]: "
                            )
                            .strip()
                            .lower()
                        )
                    except (EOFError, KeyboardInterrupt):
                        sys.stdout.write("\nReview cancelled.\n")
                        return 0

                    if choice in ("a", "accept", "merge"):
                        try:
                            prev_head = str(primary_repo.head.commit.hexsha)
                            primary_repo.git.merge("--ff-only", b_name)
                            new_head = str(primary_repo.head.commit.hexsha)
                            if prev_head != new_head:
                                changed_names = primary_repo.git.diff(
                                    "--name-only", prev_head, new_head
                                ).splitlines()
                                changed_files = [f.strip() for f in changed_names if f.strip()]
                            else:
                                changed_files = []
                            _incremental_reindex(context, changed_files)
                            context.ledger.record(
                                agent_id=item["agent_id"],
                                session_id=item["session_id"],
                                tool_name="merge_branch",
                                parameters={"branch": b_name, "strategy": "ff-only"},
                                result_summary=(
                                    f"Fast-forward merged '{b_name}' "
                                    f"({len(changed_files)} files changed)"
                                ),
                            )
                            sys.stdout.write(f"✓ Fast-forward merged '{b_name}'.\n")
                        except Exception as err:
                            sys.stderr.write(f"⚠ Fast-forward merge failed for '{b_name}': {err}\n")
                        break
                    elif choice in ("r", "reject", "delete"):
                        try:
                            conf = (
                                prompt_input(f"Confirm delete branch '{b_name}'? [y/N]: ")
                                .strip()
                                .lower()
                            )
                        except (EOFError, KeyboardInterrupt):
                            conf = "n"
                        if conf in ("y", "yes"):
                            try:
                                wt_repo = git_mgr.ensure_worktree()
                                if (
                                    not wt_repo.head.is_detached
                                    and wt_repo.active_branch.name == b_name
                                ):
                                    wt_repo.git.checkout("--detach")
                            except Exception:
                                pass
                            primary_repo.git.branch("-D", b_name)
                            context.ledger.record(
                                agent_id=item["agent_id"],
                                session_id=item["session_id"],
                                tool_name="reject_branch",
                                parameters={"branch": b_name},
                                result_summary=f"Rejected and deleted branch '{b_name}'",
                            )
                            sys.stdout.write(f"✗ Rejected and deleted branch '{b_name}'.\n")
                        else:
                            sys.stdout.write("Reject cancelled.\n")
                        break
                    elif choice in ("s", "skip", "next"):
                        sys.stdout.write(f"Skipped '{b_name}'.\n")
                        break
                    elif choice in ("q", "quit", "exit"):
                        sys.stdout.write("Exiting review.\n")
                        return 0
                    else:
                        sys.stdout.write("Invalid option. Please enter 'a', 'r', 's', or 'q'.\n")

        return 0
    finally:
        if close_ctx_on_exit and context is not None:
            context.shutdown()


def run_reindex(
    vault_path: Path | str | None = None,
    config_path: Path | str | None = None,
    database_dir: Path | str | None = None,
    quiet: bool = False,
    embedder: LocalEmbedder | None = None,
) -> int:
    """Execute 'reindex' subcommand forcing full indexing of configured vault."""
    start_time = time.monotonic()
    context = ServerContext(
        vault_path=vault_path,
        config_path=config_path,
        database_dir=database_dir,
        embedder=embedder,
    )
    try:
        if not quiet:
            sys.stdout.write(f"Reindexing vault at: {context.vault_path} ...\n")

        summary = context.pipeline.index_all(force=True)
        chunks_added = context._populate_bm25_from_vector_store()
        duration = time.monotonic() - start_time

        if not quiet:
            sys.stdout.write(
                f"✓ Vault reindexed successfully in {duration:.2f}s: "
                f"{summary.notes_processed} notes processed, "
                f"{summary.chunks_created} chunks created, "
                f"{summary.edges_created} edges extracted, "
                f"{chunks_added} chunks loaded in BM25.\n"
            )
        return 0
    finally:
        context.shutdown()


def _resolve_paths(
    vault_path: Path | str | None = None,
    config_path: Path | str | None = None,
    database_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    """Resolve vault path and database directory safely with fallbacks."""
    overrides: dict[str, Any] = {}
    if vault_path:
        overrides["vault_path"] = Path(vault_path)
    if database_dir:
        overrides["database_dir"] = Path(database_dir)

    try:
        cfg = load_config(config_path=config_path, **overrides)
        eff_vault = cfg.vault_path.resolve()
        eff_db = cfg.database_dir.resolve()
    except Exception:
        eff_vault = Path(vault_path).expanduser().resolve() if vault_path else Path.cwd().resolve()
        eff_db = (
            Path(database_dir).expanduser().resolve()
            if database_dir
            else (Path.home() / ".synapse").resolve()
        )
    return eff_vault, eff_db


def run_decay(
    vault_path: Path | str | None = None,
    config_path: Path | str | None = None,
    database_dir: Path | str | None = None,
    stale_draft_days: int = 14,
    abandoned_branch_days: int = 7,
    similarity_threshold: float = 0.88,
    output_format: str = "markdown",
    output_file: Path | str | None = None,
) -> int:
    """Execute 'decay' subcommand scanning vault health and printing report."""
    eff_vault, eff_db = _resolve_paths(
        vault_path=vault_path,
        config_path=config_path,
        database_dir=database_dir,
    )

    report = scan_decay(
        vault_path=eff_vault,
        database_dir=eff_db,
        max_draft_age_days=stale_draft_days,
        branch_age_days=abandoned_branch_days,
        similarity_threshold=similarity_threshold,
    )

    if output_format.lower() == "json":
        report_str = json.dumps(report, indent=2)
    else:
        report_str = format_decay_report(report)

    if output_file:
        out_p = Path(output_file).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report_str, encoding="utf-8")
        sys.stdout.write(f"Decay report saved to: {out_p}\n")

    sys.stdout.write(report_str + "\n")
    return 0


def run_purge(
    database_dir: Path | str | None = None,
    vault_path: Path | str | None = None,
    config_path: Path | str | None = None,
    include_ledger: bool = False,
    force: bool = False,
    input_fn: Any | None = None,
) -> int:
    """Execute 'purge' subcommand purging local indexes and caches."""
    prompt_input = input_fn or input
    eff_vault, eff_db = _resolve_paths(
        vault_path=vault_path,
        config_path=config_path,
        database_dir=database_dir,
    )

    if not force:
        try:
            ans = (
                prompt_input(
                    "Are you sure you want to purge all local indexes and cache files "
                    f"in '{eff_db}'? (Vault markdown notes will NOT be deleted) [y/N]: "
                )
                .strip()
                .lower()
            )
        except (EOFError, KeyboardInterrupt):
            ans = "n"

        if ans not in ("y", "yes"):
            sys.stdout.write("Purge aborted.\n")
            return 0

    stats = purge_cache(
        database_dir=eff_db,
        vault_path=eff_vault,
        include_ledger=include_ledger,
    )

    files_count = len(stats["purged_files"])
    dirs_count = len(stats["purged_dirs"])
    bytes_freed = stats["bytes_freed"]

    sys.stdout.write(
        f"✓ Purge complete: {files_count} file(s) and {dirs_count} directory(s) removed "
        f"({bytes_freed} bytes freed).\n"
        "Vault markdown files remained completely untouched.\n"
    )
    return 0


def run_ledger_prune(
    older_than: str = "30d",
    database_dir: Path | str | None = None,
    config_path: Path | str | None = None,
    dry_run: bool = False,
    force: bool = False,
    input_fn: Any | None = None,
) -> int:
    """Execute 'ledger prune' subcommand compressing and removing expired event records."""
    prompt_input = input_fn or input
    _, eff_db = _resolve_paths(
        config_path=config_path,
        database_dir=database_dir,
    )

    ledger_file = eff_db / "ledger.jsonl"
    if not ledger_file.parent.exists():
        sys.stdout.write(f"No ledger directory found at '{eff_db}'. Nothing to prune.\n")
        return 0

    if not force and not dry_run:
        try:
            ans = (
                prompt_input(
                    f"Prune session ledger records older than {older_than} in '{eff_db}'? [y/N]: "
                )
                .strip()
                .lower()
            )
        except (EOFError, KeyboardInterrupt):
            ans = "n"

        if ans not in ("y", "yes"):
            sys.stdout.write("Prune aborted.\n")
            return 0

    manager = LedgerManager(file_path=ledger_file)
    stats = manager.prune(older_than=older_than, dry_run=dry_run)

    if dry_run:
        sys.stdout.write(
            f"[DRY RUN] Would prune {stats['events_pruned']} event(s) "
            f"older than {stats['older_than']} "
            f"({stats['bytes_freed']} bytes, "
            f"{stats['files_removed']} archive files removed, "
            f"{stats['archives_updated']} archive files rewritten, "
            f"{stats['events_retained']} retained).\n"
        )
    else:
        sys.stdout.write(
            f"✓ Pruned {stats['events_pruned']} event(s) "
            f"older than {stats['older_than']} from session ledger "
            f"({stats['bytes_freed']} bytes freed, "
            f"{stats['files_removed']} archive file(s) removed, "
            f"{stats['archives_updated']} archive file(s) rewritten, "
            f"{stats['events_retained']} retained).\n"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build unified command-line interface argument parser for Synapse."""
    parser = argparse.ArgumentParser(
        prog="synapse",
        description="Synapse: Git-Mediated Multi-Agent Memory Sidecar for Obsidian",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # 1. 'serve' subcommand
    serve_parser = subparsers.add_parser(
        "serve", help="Start the FastMCP server over stdio or HTTP (SSE)"
    )
    serve_parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "http"],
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
        help="Host address for HTTP/SSE transport (default: 127.0.0.1)",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port number for HTTP/SSE transport (default: 8765)",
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

    # 2. 'ui' subcommand
    ui_parser = subparsers.add_parser(
        "ui", help="Launch the local web review cockpit on http://localhost:8765"
    )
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

    # 3. 'review' subcommand
    review_parser = subparsers.add_parser(
        "review",
        help="Interactive terminal diff review and fast-forward merges",
    )
    review_parser.add_argument(
        "--branch",
        type=str,
        default=None,
        help="Specific pending session branch to review",
    )
    review_parser.add_argument(
        "--vault-path",
        type=str,
        default=None,
        help="Path to Obsidian vault directory",
    )
    review_parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=None,
        help="Path to synapse.yaml configuration file",
    )
    review_parser.add_argument(
        "--database-dir",
        "--db-dir",
        dest="database_dir",
        type=str,
        default=None,
        help="Path to local database storage directory (default: ~/.synapse)",
    )
    review_parser.add_argument(
        "--format",
        choices=["side-by-side", "unified"],
        default="side-by-side",
        help="Terminal diff format: side-by-side or unified (default: side-by-side)",
    )
    review_parser.add_argument(
        "--all",
        "--merge-all",
        dest="merge_all",
        action="store_true",
        default=False,
        help="Fast-forward merge all clean pending branches without prompt",
    )
    review_parser.add_argument(
        "--reject-all",
        action="store_true",
        default=False,
        help="Reject and delete all pending branches without prompt",
    )
    review_parser.add_argument(
        "--non-interactive",
        action="store_true",
        default=False,
        help="Display diffs without interactive prompts",
    )

    # 4. 'reindex' subcommand
    reindex_parser = subparsers.add_parser(
        "reindex",
        help="Force a complete reindex of the configured vault into LanceDB and SQLite",
    )
    reindex_parser.add_argument(
        "--vault-path",
        type=str,
        default=None,
        help="Path to Obsidian vault directory",
    )
    reindex_parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=None,
        help="Path to synapse.yaml configuration file",
    )
    reindex_parser.add_argument(
        "--database-dir",
        "--db-dir",
        dest="database_dir",
        type=str,
        default=None,
        help="Path to local database storage directory (default: ~/.synapse)",
    )
    reindex_parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress reindex progress messages",
    )

    # 5. 'decay' subcommand
    decay_parser = subparsers.add_parser(
        "decay",
        help="Scan vault decay and report stale drafts, abandoned branches, and broken links",
    )
    decay_parser.add_argument(
        "--vault-path",
        type=str,
        default=None,
        help="Path to Obsidian vault directory",
    )
    decay_parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=None,
        help="Path to synapse.yaml configuration file",
    )
    decay_parser.add_argument(
        "--database-dir",
        "--db-dir",
        dest="database_dir",
        type=str,
        default=None,
        help="Path to local database storage directory (default: ~/.synapse)",
    )
    decay_parser.add_argument(
        "--stale-draft-days",
        "--max-draft-age-days",
        dest="stale_draft_days",
        type=int,
        default=14,
        help="Draft age threshold in days before flagging (default: 14)",
    )
    decay_parser.add_argument(
        "--abandoned-branch-days",
        "--branch-age-days",
        dest="abandoned_branch_days",
        type=int,
        default=7,
        help="Unmerged branch age threshold in days before flagging (default: 7)",
    )
    decay_parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.88,
        help="Cosine similarity threshold for contradiction candidates (default: 0.88)",
    )
    decay_parser.add_argument(
        "--format",
        choices=["markdown", "text", "json"],
        default="markdown",
        help="Report output format: markdown, text, or json (default: markdown)",
    )
    decay_parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Path to save report output file",
    )

    # 6. 'purge' subcommand
    purge_parser = subparsers.add_parser(
        "purge",
        help="Purge local indexes, LanceDB vectors, and SQLite cache files from local storage",
    )
    purge_parser.add_argument(
        "--database-dir",
        "--db-dir",
        dest="database_dir",
        type=str,
        default=None,
        help="Path to local database storage directory (default: ~/.synapse)",
    )
    purge_parser.add_argument(
        "--vault-path",
        type=str,
        default=None,
        help="Path to Obsidian vault directory (to purge .synapse cache in vault)",
    )
    purge_parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=None,
        help="Path to synapse.yaml configuration file",
    )
    purge_parser.add_argument(
        "--include-ledger",
        action="store_true",
        default=False,
        help="Also remove session ledger event records and archives",
    )
    purge_parser.add_argument(
        "--all",
        action="store_true",
        default=False,
        help="Purge all indexes, vector databases, cache files, and session ledger logs",
    )
    purge_parser.add_argument(
        "-f",
        "--force",
        "-y",
        action="store_true",
        default=False,
        help="Skip confirmation prompt",
    )

    # 7. 'ledger' subcommand
    ledger_parser = subparsers.add_parser(
        "ledger",
        help="Manage and prune session ledger audit logs",
    )
    ledger_subparsers = ledger_parser.add_subparsers(
        dest="ledger_command", help="Ledger subcommands"
    )

    prune_parser = ledger_subparsers.add_parser(
        "prune",
        help="Compress and remove session ledger event records older than retention window",
    )
    prune_parser.add_argument(
        "--older-than",
        type=str,
        default="30d",
        help="Retention window specification (e.g. 30d, 7d, 24h, default: 30d)",
    )
    prune_parser.add_argument(
        "--database-dir",
        "--db-dir",
        dest="database_dir",
        type=str,
        default=None,
        help="Path to local database storage directory (default: ~/.synapse)",
    )
    prune_parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=None,
        help="Path to synapse.yaml configuration file",
    )
    prune_parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Simulate prune without deleting files on disk",
    )
    prune_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        default=False,
        help="Skip confirmation prompt",
    )

    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """
    Parse command-line arguments, defaulting to 'serve' if no subcommand is supplied.

    Supports:
        synapse
        synapse --transport stdio
        synapse serve --transport stdio
        synapse ui --port 8765
        synapse review
        synapse reindex
        synapse decay
        synapse purge
        synapse ledger prune --older-than 30d
    """
    parser = build_parser()
    args_list = list(argv) if argv is not None else list(sys.argv[1:])

    if not args_list:
        args_list.insert(0, "serve")
    elif args_list[0].startswith("-") and args_list[0] not in ("-h", "--help"):
        args_list.insert(0, "serve")

    return parser.parse_args(args_list)


def main(argv: Sequence[str] | None = None) -> int:
    """Main CLI entrypoint dispatcher for Synapse."""
    args = parse_args(argv)

    if args.command == "serve":
        return run_serve(args)

    if args.command == "ui":
        return run_ui(args)

    if args.command == "review":
        return run_review(
            vault_path=args.vault_path,
            config_path=args.config_path,
            database_dir=args.database_dir,
            branch=args.branch,
            format_type=args.format,
            merge_all=args.merge_all,
            reject_all=args.reject_all,
            non_interactive=args.non_interactive,
        )

    if args.command == "reindex":
        return run_reindex(
            vault_path=args.vault_path,
            config_path=args.config_path,
            database_dir=args.database_dir,
            quiet=args.quiet,
        )

    if args.command == "decay":
        return run_decay(
            vault_path=args.vault_path,
            config_path=args.config_path,
            database_dir=args.database_dir,
            stale_draft_days=args.stale_draft_days,
            abandoned_branch_days=args.abandoned_branch_days,
            similarity_threshold=args.similarity_threshold,
            output_format=args.format,
            output_file=args.output,
        )

    if args.command == "purge":
        return run_purge(
            database_dir=args.database_dir,
            vault_path=args.vault_path,
            config_path=args.config_path,
            include_ledger=args.include_ledger or args.all,
            force=args.force,
        )

    if args.command == "ledger":
        if getattr(args, "ledger_command", None) == "prune":
            return run_ledger_prune(
                older_than=args.older_than,
                database_dir=args.database_dir,
                config_path=args.config_path,
                dry_run=args.dry_run,
                force=args.force,
            )
        else:
            parser = build_parser()
            if parser._subparsers:
                for action in parser._subparsers._actions:
                    if isinstance(action, argparse._SubParsersAction):
                        ledger_p = action.choices.get("ledger")
                        if ledger_p:
                            ledger_p.print_help()
                            return 0
            parser.print_help()
            return 0

    return 0


__all__ = [
    "build_parser",
    "main",
    "parse_args",
    "purge_cache",
    "render_terminal_diff",
    "run_decay",
    "run_ledger_prune",
    "run_purge",
    "run_reindex",
    "run_review",
    "run_serve",
    "run_ui",
]

if __name__ == "__main__":
    sys.exit(main())
