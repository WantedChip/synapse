"""
Embedded Starlette/Uvicorn HTTP daemon and REST API server for Synapse.

Exposes the 9 REST endpoints for the web review cockpit, topological graph explorer,
session ledger timeline, and retrieval playground, with local CORS and static file serving.
"""

from __future__ import annotations

import logging
import re
import tempfile
import threading
import time
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import git
import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from synapse.graph.traverse import expand_subgraph
from synapse.models import GraphNode
from synapse.retrieval.hybrid import hybrid_search
from synapse.server import ServerContext, setup_logging, setup_signal_handlers
from synapse.storage.graph_store import _normalize_path
from synapse.write.patcher import parse_unified_diff

logger = logging.getLogger("synapse.ui_server")


def _get_raw_error_stdout(e: git.exc.GitCommandError) -> str:
    """Extract raw stdout string from GitCommandError across platforms."""
    if len(e.args) > 3 and isinstance(e.args[3], (bytes, str)):
        val = e.args[3]
        return val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val)
    s = str(e.stdout or "")
    if s.startswith("\n  stdout: '") and s.endswith("'"):
        return s[len("\n  stdout: '") : -1]
    return s


def _parse_conflict_text(conflict_content: str) -> list[dict[str, Any]]:
    """Parse a file with git conflict markers into structured hunks."""
    hunks: list[dict[str, Any]] = []
    lines = conflict_content.splitlines(keepends=True)
    in_conflict = False
    in_theirs = False
    ours_buf: list[str] = []
    theirs_buf: list[str] = []
    clean_buf: list[str] = []

    for line in lines:
        if line.startswith("<<<<<<<"):
            if clean_buf:
                hunks.append({"type": "clean", "content": "".join(clean_buf)})
                clean_buf = []
            in_conflict = True
            in_theirs = False
            ours_buf = []
            theirs_buf = []
        elif line.startswith("=======") and in_conflict:
            in_theirs = True
        elif line.startswith(">>>>>>>") and in_conflict:
            hunks.append(
                {
                    "type": "conflict",
                    "ours": "".join(ours_buf),
                    "theirs": "".join(theirs_buf),
                }
            )
            in_conflict = False
            in_theirs = False
            ours_buf = []
            theirs_buf = []
        else:
            if in_conflict:
                if in_theirs:
                    theirs_buf.append(line)
                else:
                    ours_buf.append(line)
            else:
                clean_buf.append(line)

    if clean_buf:
        hunks.append({"type": "clean", "content": "".join(clean_buf)})

    return hunks


def _find_conflicts_and_hunks(
    primary_repo: git.Repo,
    base_branch: str,
    branch_name: str,
) -> list[dict[str, Any]]:
    """Detect merge conflicts between base_branch and branch_name and return structured hunks."""
    conflicts: list[dict[str, Any]] = []
    stages: dict[str, dict[int, str]] = {}

    try:
        primary_repo.git.merge_tree("--write-tree", base_branch, branch_name)
        return []
    except git.exc.GitCommandError as e:
        stdout = _get_raw_error_stdout(e)
        for line in stdout.splitlines():
            line_str = line.strip()
            m = re.match(r"^\d+\s+([0-9a-fA-F]+)\s+([123])\t(.*)$", line_str)
            if m:
                sha = m.group(1)
                stage_num = int(m.group(2))
                fname = m.group(3).strip()
                stages.setdefault(fname, {})[stage_num] = sha

        conflict_files = set(stages.keys())
        for m in re.finditer(r"CONFLICT\s*\([^)]*\):\s*Merge conflict in\s+(.*)", stdout):
            conflict_files.add(m.group(1).strip())

        for file_path in sorted(conflict_files):
            file_stages = stages.get(file_path, {})
            base_sha = file_stages.get(1)
            our_sha = file_stages.get(2)
            their_sha = file_stages.get(3)

            base_text = ""
            our_text = ""
            their_text = ""

            try:
                if base_sha:
                    base_text = primary_repo.git.cat_file("-p", base_sha)
                if our_sha:
                    our_text = primary_repo.git.cat_file("-p", our_sha)
                elif primary_repo.working_tree_dir:
                    p = Path(primary_repo.working_tree_dir) / file_path
                    if p.is_file():
                        our_text = p.read_text(encoding="utf-8", errors="replace")
                if their_sha:
                    their_text = primary_repo.git.cat_file("-p", their_sha)
                else:
                    their_text = primary_repo.git.show(f"{branch_name}:{file_path}")
            except Exception as read_err:
                logger.warning(
                    f"Error reading blob content for conflicted file {file_path}: {read_err}"
                )

            conflict_content = ""
            try:
                with tempfile.TemporaryDirectory() as td:
                    b_file = Path(td) / "base"
                    o_file = Path(td) / "ours"
                    t_file = Path(td) / "theirs"
                    b_file.write_text(base_text, encoding="utf-8")
                    o_file.write_text(our_text, encoding="utf-8")
                    t_file.write_text(their_text, encoding="utf-8")
                    try:
                        g = git.Git(td)
                        conflict_content = g.merge_file(
                            "-p",
                            "-L",
                            base_branch,
                            "-L",
                            "base",
                            "-L",
                            branch_name,
                            str(o_file),
                            str(b_file),
                            str(t_file),
                        )
                    except git.exc.GitCommandError as mf_err:
                        conflict_content = _get_raw_error_stdout(mf_err)
            except Exception as mf_e:
                logger.warning(f"Error generating merge-file for {file_path}: {mf_e}")
                conflict_content = (
                    f"<<<<<<< {base_branch}\n{our_text}\n"
                    f"=======\n{their_text}\n"
                    f">>>>>>> {branch_name}\n"
                )

            parsed_hunks = _parse_conflict_text(conflict_content)
            conflicts.append(
                {
                    "file": file_path,
                    "conflict_content": conflict_content,
                    "hunks": parsed_hunks,
                    "base_content": base_text,
                    "our_content": our_text,
                    "their_content": their_text,
                }
            )

    return conflicts


def _extract_reasoning_and_diff(
    primary_repo: git.Repo,
    branch_name: str,
    base_branch: str,
) -> dict[str, Any]:
    """Generate structured diff, hunks, old/new lines, and extracted reasoning section."""
    diff_text = str(primary_repo.git.diff(base_branch, branch_name))

    try:
        raw_hunks = parse_unified_diff(diff_text)
    except Exception:
        raw_hunks = []

    try:
        modified_files = [
            f.strip()
            for f in primary_repo.git.diff("--name-only", base_branch, branch_name).splitlines()
            if f.strip()
        ]
    except Exception:
        modified_files = []

    reasoning = ""
    for mf in modified_files:
        try:
            content = str(primary_repo.git.show(f"{branch_name}:{mf}"))
            m = re.search(
                r"##\s*Why\s*\(agent's reasoning\)\s*\n+(.*?)(?=\n##|\Z)",
                content,
                re.DOTALL | re.IGNORECASE,
            )
            if m:
                reasoning = m.group(1).strip()
                break
        except Exception:
            continue

    if not reasoning:
        try:
            branch_commit = primary_repo.commit(branch_name)
            msg = str(branch_commit.message or "").strip()
            if ":" in msg:
                reasoning = msg.split(":", 1)[1].strip()
            else:
                reasoning = msg
        except Exception:
            reasoning = ""

    old_lines: list[str] = []
    new_lines: list[str] = []
    serialized_hunks: list[dict[str, Any]] = []

    for h in raw_hunks:
        serialized_hunks.append(
            {
                "old_start": h.old_start,
                "old_count": h.old_count,
                "new_start": h.new_start,
                "new_count": h.new_count,
                "header": f"@@ -{h.old_start},{h.old_count} +{h.new_start},{h.new_count} @@",
                "lines": [{"op": op, "text": text} for op, text in h.lines],
            }
        )
        for op, text in h.lines:
            if op in ("-", " "):
                old_lines.append(text)
            if op in ("+", " "):
                new_lines.append(text)

    files_list: list[dict[str, Any]] = []
    for mf in modified_files:
        try:
            file_diff = str(primary_repo.git.diff(base_branch, branch_name, "--", mf))
            file_hunks = parse_unified_diff(file_diff)
        except Exception:
            file_diff = ""
            file_hunks = []

        f_old: list[str] = []
        f_new: list[str] = []
        f_shunks: list[dict[str, Any]] = []
        for fh in file_hunks:
            f_shunks.append(
                {
                    "old_start": fh.old_start,
                    "old_count": fh.old_count,
                    "new_start": fh.new_start,
                    "new_count": fh.new_count,
                    "header": (
                        f"@@ -{fh.old_start},{fh.old_count} +{fh.new_start},{fh.new_count} @@"
                    ),
                    "lines": [{"op": op, "text": text} for op, text in fh.lines],
                }
            )
            for op, text in fh.lines:
                if op in ("-", " "):
                    f_old.append(text)
                if op in ("+", " "):
                    f_new.append(text)

        files_list.append(
            {
                "path": mf,
                "diff": file_diff,
                "hunks": f_shunks,
                "old_lines": f_old,
                "new_lines": f_new,
            }
        )

    return {
        "branch": branch_name,
        "base_branch": base_branch,
        "diff": diff_text,
        "reasoning": reasoning,
        "hunks": serialized_hunks,
        "old_lines": old_lines,
        "new_lines": new_lines,
        "modified_files": modified_files,
        "files": files_list,
    }


def _get_pending_branches_info(context: ServerContext) -> list[dict[str, Any]]:
    """List all active unmerged agent session branches awaiting review."""
    git_mgr = context.git_manager
    if git_mgr is None:
        try:
            git_mgr = context.get_git_manager()
        except Exception:
            return []

    if not git_mgr.has_commits():
        return []

    base_branch = git_mgr.get_default_branch()
    try:
        base_commit = git_mgr.primary_repo.commit(base_branch)
    except Exception:
        return []

    candidate_branches = git_mgr.list_session_branches()
    pending_list: list[dict[str, Any]] = []

    for branch_name in candidate_branches:
        parts = branch_name.split("/")
        if len(parts) < 3 or parts[0] != "agent":
            continue

        b_agent_id = parts[1]
        b_session_id = "/".join(parts[2:])

        try:
            branch_commit = git_mgr.primary_repo.commit(branch_name)
        except Exception:
            continue

        try:
            if git_mgr.primary_repo.is_ancestor(branch_commit, base_commit):
                continue
        except Exception:
            pass

        try:
            diff_names = git_mgr.primary_repo.git.diff(
                "--name-only", base_branch, branch_name
            ).splitlines()
            modified_files = [f.strip() for f in diff_names if f.strip()]
        except Exception:
            modified_files = []

        insertions = 0
        deletions = 0
        diff_summary = ""
        try:
            numstat = git_mgr.primary_repo.git.diff("--numstat", base_branch, branch_name).strip()
            for line in numstat.splitlines():
                p = line.split("\t")
                if len(p) >= 2:
                    if p[0].isdigit():
                        insertions += int(p[0])
                    if p[1].isdigit():
                        deletions += int(p[1])

            shortstat = git_mgr.primary_repo.git.diff(
                "--shortstat", base_branch, branch_name
            ).strip()
            if shortstat:
                diff_summary = shortstat
            else:
                fc = len(modified_files)
                f_str = f"{fc} file changed" if fc == 1 else f"{fc} files changed"
                diff_summary = f"{f_str}, {insertions} insertions(+), {deletions} deletions(-)"
        except Exception:
            fc = len(modified_files)
            f_str = f"{fc} file changed" if fc == 1 else f"{fc} files changed"
            diff_summary = f"{f_str}, {insertions} insertions(+), {deletions} deletions(-)"

        author_name = branch_commit.author.name or b_agent_id
        author_email = branch_commit.author.email
        author_str = f"{author_name} <{author_email}>" if author_email else author_name

        dt = branch_commit.authored_datetime
        ts_str = dt.isoformat()

        raw_msg = branch_commit.message
        commit_msg_str = (
            raw_msg.decode("utf-8", errors="replace").strip()
            if isinstance(raw_msg, bytes)
            else str(raw_msg or "").strip()
        )

        pending_list.append(
            {
                "branch": branch_name,
                "agent_id": b_agent_id,
                "session_id": b_session_id,
                "author": author_str,
                "timestamp": ts_str,
                "commit_sha": branch_commit.hexsha,
                "commit_message": commit_msg_str,
                "files_touched": modified_files,
                "modified_files": modified_files,
                "diff_summary": diff_summary,
                "files_changed": len(modified_files),
                "insertions": insertions,
                "deletions": deletions,
            }
        )

    return pending_list


def _incremental_reindex(context: ServerContext, changed_paths: Sequence[str]) -> None:
    """Reindex changed notes in the vector and graph stores, and sync the BM25 index."""
    if not changed_paths or context.pipeline is None:
        return

    for rel_path in changed_paths:
        norm_path = _normalize_path(rel_path)
        if not norm_path.lower().endswith(".md"):
            continue

        try:
            indexed = context.pipeline.index_file(norm_path)
            if indexed:
                chunks = context.vector_store.get_by_note_path(norm_path)
                context.bm25_index.add_chunks(chunks)
            else:
                context.bm25_index.remove_note_chunks(norm_path)
        except Exception as e:
            logger.warning(f"Error during incremental reindex for '{norm_path}': {e}")

    try:
        context.pipeline.save_state()
    except Exception as e:
        logger.warning(f"Error saving pipeline state: {e}")


# --- Starlette Endpoint Handlers ---


async def handle_status(request: Request) -> JSONResponse:
    """GET /api/status: Returns server, vault, and pending branch statistics."""
    context: ServerContext = request.app.state.context
    pending_list = _get_pending_branches_info(context)
    return JSONResponse(
        {
            "status": "ok",
            "vault_path": str(context.vault_path),
            "pending_branches": len(pending_list),
            "index_ready": context.is_running
            or bool(context.vector_store and context.vector_store.count() >= 0),
            "vector_chunks_count": context.vector_store.count() if context.vector_store else 0,
            "bm25_chunks_count": context.bm25_index.count() if context.bm25_index else 0,
            "watcher_running": context.watcher.is_running if context.watcher else False,
        }
    )


async def handle_pending(request: Request) -> JSONResponse:
    """GET /api/pending: Returns list of pending agent branches with author and touched files."""
    context: ServerContext = request.app.state.context
    pending_list = _get_pending_branches_info(context)
    if request.query_params.get("wrap") == "true":
        return JSONResponse({"branches": pending_list, "count": len(pending_list)})
    return JSONResponse(pending_list)


async def handle_diff(request: Request) -> JSONResponse:
    """GET /api/diff?branch={branch}: Returns structured diff payload."""
    context: ServerContext = request.app.state.context
    branch = request.query_params.get("branch")
    if not branch or not branch.strip():
        return JSONResponse({"error": "Missing 'branch' query parameter."}, status_code=400)

    clean_branch = branch.strip()
    git_mgr = context.git_manager
    if git_mgr is None:
        try:
            git_mgr = context.get_git_manager()
        except Exception as e:
            return JSONResponse({"error": f"Git repository unavailable: {e}"}, status_code=500)

    heads = [h.name for h in git_mgr.primary_repo.heads]
    if clean_branch not in heads:
        return JSONResponse({"error": f"Branch '{clean_branch}' not found."}, status_code=404)

    base_branch = git_mgr.get_default_branch()
    payload = _extract_reasoning_and_diff(git_mgr.primary_repo, clean_branch, base_branch)
    return JSONResponse(payload)


async def handle_merge(request: Request) -> JSONResponse:
    """POST /api/merge: Attempts git merge --ff-only and incremental reindexing."""
    context: ServerContext = request.app.state.context
    try:
        body = await request.json()
    except Exception:
        body = {}

    branch = body.get("branch")
    if not branch or not isinstance(branch, str) or not branch.strip():
        return JSONResponse(
            {"error": "Missing 'branch' parameter in request body."}, status_code=400
        )

    clean_branch = branch.strip()
    git_mgr = context.git_manager
    if git_mgr is None:
        try:
            git_mgr = context.get_git_manager()
        except Exception as e:
            return JSONResponse({"error": f"Git repository unavailable: {e}"}, status_code=500)

    primary_repo = git_mgr.primary_repo
    heads = [h.name for h in primary_repo.heads]
    if clean_branch not in heads:
        return JSONResponse(
            {"error": f"Branch '{clean_branch}' not found in repository."}, status_code=404
        )

    base_branch = git_mgr.get_default_branch()

    try:
        prev_head = str(primary_repo.head.commit.hexsha)
        primary_repo.git.merge("--ff-only", clean_branch)
        new_head = str(primary_repo.head.commit.hexsha)

        if prev_head != new_head:
            changed_names = primary_repo.git.diff("--name-only", prev_head, new_head).splitlines()
            changed_files = [f.strip() for f in changed_names if f.strip()]
        else:
            changed_files = []

        _incremental_reindex(context, changed_files)

        parts = clean_branch.split("/")
        agent_id = parts[1] if len(parts) >= 2 else "agent"
        session_id = "/".join(parts[2:]) if len(parts) >= 3 else "default"
        context.ledger.record(
            agent_id=agent_id,
            session_id=session_id,
            tool_name="merge_branch",
            parameters={"branch": clean_branch, "strategy": "ff-only"},
            result_summary=(
                f"Fast-forward merged '{clean_branch}' into '{base_branch}' "
                f"({len(changed_files)} files changed)"
            ),
        )

        return JSONResponse(
            {
                "status": "merged",
                "commit": new_head,
                "prev_commit": prev_head,
                "branch": clean_branch,
                "files_changed": changed_files,
            }
        )
    except git.exc.GitCommandError:
        conflicts = _find_conflicts_and_hunks(primary_repo, base_branch, clean_branch)
        return JSONResponse(
            {
                "status": "conflict",
                "error": "Merge conflict detected or fast-forward merge not possible.",
                "branch": clean_branch,
                "base_branch": base_branch,
                "conflicts": conflicts,
            },
            status_code=409,
        )


async def handle_reject(request: Request) -> JSONResponse:
    """POST /api/reject: Deletes branch via git branch -D."""
    context: ServerContext = request.app.state.context
    try:
        body = await request.json()
    except Exception:
        body = {}

    branch = body.get("branch")
    if not branch or not isinstance(branch, str) or not branch.strip():
        return JSONResponse(
            {"error": "Missing 'branch' parameter in request body."}, status_code=400
        )

    clean_branch = branch.strip()
    git_mgr = context.git_manager
    if git_mgr is None:
        try:
            git_mgr = context.get_git_manager()
        except Exception as e:
            return JSONResponse({"error": f"Git repository unavailable: {e}"}, status_code=500)

    primary_repo = git_mgr.primary_repo
    heads = [h.name for h in primary_repo.heads]
    if clean_branch not in heads:
        return JSONResponse(
            {"error": f"Branch '{clean_branch}' not found in repository."}, status_code=404
        )

    try:
        wt_repo = git_mgr.ensure_worktree()
        if not wt_repo.head.is_detached and wt_repo.active_branch.name == clean_branch:
            wt_repo.git.checkout("--detach")
    except Exception as wt_e:
        logger.warning(f"Error detaching worktree prior to branch delete: {wt_e}")

    try:
        primary_repo.git.branch("-D", clean_branch)
    except git.exc.GitCommandError as b_err:
        return JSONResponse(
            {"error": f"Failed to delete branch '{clean_branch}': {b_err}"}, status_code=500
        )

    parts = clean_branch.split("/")
    agent_id = parts[1] if len(parts) >= 2 else "agent"
    session_id = "/".join(parts[2:]) if len(parts) >= 3 else "default"
    context.ledger.record(
        agent_id=agent_id,
        session_id=session_id,
        tool_name="reject_branch",
        parameters={"branch": clean_branch},
        result_summary=f"Rejected and deleted branch '{clean_branch}'",
    )

    return JSONResponse(
        {
            "status": "rejected",
            "branch": clean_branch,
        }
    )


async def handle_undo(request: Request) -> JSONResponse:
    """POST /api/undo: Rolls back recent merge via git reset --hard to target commit or HEAD~1."""
    context: ServerContext = request.app.state.context
    try:
        body = await request.json()
    except Exception:
        body = {}

    git_mgr = context.git_manager
    if git_mgr is None:
        try:
            git_mgr = context.get_git_manager()
        except Exception as e:
            return JSONResponse({"error": f"Git repository unavailable: {e}"}, status_code=500)

    primary_repo = git_mgr.primary_repo
    target_commit = body.get("target_commit")
    branch = body.get("branch")

    try:
        prev_head = str(primary_repo.head.commit.hexsha)
        if target_commit and isinstance(target_commit, str) and target_commit.strip():
            primary_repo.git.reset("--hard", target_commit.strip())
        else:
            primary_repo.git.reset("--hard", "HEAD~1")
        new_head = str(primary_repo.head.commit.hexsha)

        if prev_head != new_head:
            changed_names = primary_repo.git.diff("--name-only", prev_head, new_head).splitlines()
            changed_files = [f.strip() for f in changed_names if f.strip()]
        else:
            changed_files = []

        _incremental_reindex(context, changed_files)

        context.ledger.record(
            agent_id="human",
            session_id="ui",
            tool_name="undo_merge",
            parameters={"branch": branch or "unknown", "reset_to": new_head},
            result_summary=f"Rolled back merge from {prev_head[:7]} to {new_head[:7]}",
        )

        return JSONResponse(
            {
                "status": "undone",
                "commit": new_head,
                "branch": branch,
                "files_reverted": changed_files,
            }
        )
    except Exception as e:
        logger.error(f"Error executing merge undo: {e}", exc_info=True)
        return JSONResponse({"error": f"Failed to undo merge: {e}"}, status_code=500)


async def handle_resolve_conflict(request: Request) -> JSONResponse:
    """POST /api/resolve_conflict: Stages and commits merge resolution."""
    context: ServerContext = request.app.state.context
    try:
        body = await request.json()
    except Exception:
        body = {}

    branch = body.get("branch")
    resolved_files = body.get("resolved_files")

    if not branch or not isinstance(branch, str) or not branch.strip():
        return JSONResponse(
            {"error": "Missing 'branch' parameter in request body."}, status_code=400
        )
    if not isinstance(resolved_files, dict) or not resolved_files:
        return JSONResponse(
            {"error": "Missing 'resolved_files' dictionary in request body."}, status_code=400
        )

    clean_branch = branch.strip()
    git_mgr = context.git_manager
    if git_mgr is None:
        try:
            git_mgr = context.get_git_manager()
        except Exception as e:
            return JSONResponse({"error": f"Git repository unavailable: {e}"}, status_code=500)

    primary_repo = git_mgr.primary_repo
    heads = [h.name for h in primary_repo.heads]
    if clean_branch not in heads:
        return JSONResponse(
            {"error": f"Branch '{clean_branch}' not found in repository."}, status_code=404
        )

    base_branch = git_mgr.get_default_branch()

    try:
        try:
            primary_repo.git.merge(clean_branch, "--no-commit")
        except git.exc.GitCommandError:
            pass

        vault_root = context.vault_path
        staged_files: list[str] = []
        for rel_path, content in resolved_files.items():
            norm_rel = _normalize_path(rel_path)
            target = (vault_root / norm_rel).resolve()
            target.relative_to(vault_root.resolve())

            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            primary_repo.git.add(norm_rel)
            staged_files.append(norm_rel)

        commit_msg = f"Merge branch '{clean_branch}' (conflict resolved)"
        primary_repo.git.commit("-m", commit_msg)
        new_head = str(primary_repo.head.commit.hexsha)

        _incremental_reindex(context, staged_files)

        parts = clean_branch.split("/")
        agent_id = parts[1] if len(parts) >= 2 else "agent"
        session_id = "/".join(parts[2:]) if len(parts) >= 3 else "default"
        context.ledger.record(
            agent_id=agent_id,
            session_id=session_id,
            tool_name="resolve_conflict",
            parameters={"branch": clean_branch, "resolved_files": staged_files},
            result_summary=f"Resolved conflicts and merged '{clean_branch}' into '{base_branch}'",
        )

        return JSONResponse(
            {
                "status": "resolved",
                "commit": new_head,
                "branch": clean_branch,
                "resolved_files": staged_files,
            }
        )
    except Exception as e:
        logger.error(f"Error resolving conflict for branch '{clean_branch}': {e}", exc_info=True)
        return JSONResponse({"error": f"Conflict resolution failed: {e}"}, status_code=500)


def _extract_node_tags(n: GraphNode) -> list[str]:
    """Safely extract tags list from node attributes or frontmatter dictionary."""
    if n.tags:
        return list(n.tags)
    if isinstance(n.frontmatter, dict) and "tags" in n.frontmatter:
        val = n.frontmatter["tags"]
        if isinstance(val, list):
            return [str(t) for t in val]
        if isinstance(val, str):
            return [val]
    return []


async def handle_graph(request: Request) -> JSONResponse:
    """GET /api/graph?note={path}&depth={k}: Returns graph nodes and edges for D3 canvas."""
    context: ServerContext = request.app.state.context
    note_path = request.query_params.get("note")
    depth_str = request.query_params.get("depth", "2")
    try:
        depth = max(1, int(depth_str))
    except (ValueError, TypeError):
        depth = 2

    if note_path and note_path.strip():
        clean_note = note_path.strip()
        target_seed = clean_note
        if context.graph_store.get_node(clean_note) is None:
            if not clean_note.endswith(".md") and context.graph_store.get_node(f"{clean_note}.md"):
                target_seed = f"{clean_note}.md"
            elif clean_note.endswith(".md") and context.graph_store.get_node(clean_note[:-3]):
                target_seed = clean_note[:-3]

        subgraph = expand_subgraph(
            graph_store=context.graph_store,
            seed_notes=[target_seed],
            max_depth=depth,
        )
        nodes_data = [
            {
                "id": n.id,
                "title": n.title,
                "status": n.status,
                "mtime": n.mtime,
                "tags": _extract_node_tags(n),
                "path": n.path or n.id,
                "frontmatter": n.frontmatter,
            }
            for n in subgraph.nodes
        ]
        edges_data = [
            {
                "id": e.id,
                "source": e.source_id,
                "target": e.target_id,
                "type": e.type,
                "weight": e.weight,
                "context_snippet": e.context_snippet,
            }
            for e in subgraph.edges
        ]
    else:
        all_nodes = context.graph_store.list_nodes(limit=200)
        nodes_data = [
            {
                "id": n.id,
                "title": n.title,
                "status": n.status,
                "mtime": n.mtime,
                "tags": _extract_node_tags(n),
                "path": n.path or n.id,
                "frontmatter": n.frontmatter,
            }
            for n in all_nodes
        ]
        cursor = context.graph_store.conn.execute(
            "SELECT id, source_id, target_id, type, weight, context_snippet FROM edges LIMIT 500;"
        )
        edges_data = [
            {
                "id": row["id"],
                "source": row["source_id"],
                "target": row["target_id"],
                "type": row["type"],
                "weight": row["weight"],
                "context_snippet": row["context_snippet"],
            }
            for row in cursor.fetchall()
        ]

    return JSONResponse(
        {
            "nodes": nodes_data,
            "edges": edges_data,
        }
    )


async def handle_ledger(request: Request) -> JSONResponse:
    """GET /api/ledger: Returns recent ledger events from LedgerManager."""
    context: ServerContext = request.app.state.context
    limit_str = request.query_params.get("limit", "50")
    try:
        limit = max(1, int(limit_str))
    except (ValueError, TypeError):
        limit = 50

    agent_id = request.query_params.get("agent_id")
    session_id = request.query_params.get("session_id")
    reverse = request.query_params.get("reverse", "true").lower() in ("true", "1")
    include_archived = request.query_params.get("include_archived", "false").lower() in (
        "true",
        "1",
    )

    events = context.ledger.get_events(
        agent_id=agent_id,
        session_id=session_id,
        limit=limit,
        reverse=reverse,
        include_archived=include_archived,
    )
    events_data = [e.model_dump(mode="json") for e in events]
    if request.query_params.get("wrap") == "true":
        return JSONResponse({"events": events_data, "count": len(events_data)})
    return JSONResponse(events_data)


async def handle_search(request: Request) -> JSONResponse:
    """POST /api/search: Runs hybrid retrieval and returns results with score breakdowns."""
    context: ServerContext = request.app.state.context
    try:
        body = await request.json()
    except Exception:
        body = {}

    query = body.get("query", "")
    if isinstance(query, str):
        query = query.strip()
    else:
        query = ""

    if not query:
        return JSONResponse({"error": "Query string is required in request body."}, status_code=400)

    try:
        top_k = max(1, int(body.get("top_k", 10)))
    except (ValueError, TypeError):
        top_k = 10

    tag_filter = body.get("tag")
    clean_tag = (
        tag_filter.strip().lstrip("#").lower()
        if tag_filter and isinstance(tag_filter, str) and tag_filter.strip()
        else None
    )

    include_superseded = bool(body.get("include_superseded", True))
    as_of = body.get("as_of")
    historical = bool(body.get("historical", False))

    fetch_limit = max(top_k * 5, 25) if clean_tag else max(top_k * 3, 20)
    candidates = hybrid_search(
        query=query,
        top_k=fetch_limit,
        vector_store=context.vector_store,
        bm25_index=context.bm25_index,
        embedder=context.embedder,
        graph_store=context.graph_store,
        channel_limit=fetch_limit,
        rerank_alpha=context.config.rerank_alpha,
        include_superseded=include_superseded,
        as_of=as_of,
        historical=historical,
        temporal_decay=True,
    )

    filtered = []
    for c in candidates:
        if clean_tag:
            c_tags = [t.strip().lstrip("#").lower() for t in getattr(c, "tags", [])]
            match = clean_tag in c_tags
            if not match and context.graph_store is not None:
                notes_with_tag = context.graph_store.get_notes_for_tag(clean_tag)
                match = any(n.id == c.note_path for n in notes_with_tag)
            if not match:
                continue
        filtered.append(c)

    results: list[dict[str, Any]] = []
    for item in filtered[:top_k]:
        score_val = getattr(item, "final_score", item.score)
        graph_boost = getattr(item, "graph_score", 0.0)
        v_score = item.vector_score
        b_score = item.bm25_score

        results.append(
            {
                "note_path": item.note_path,
                "header_path": item.header_path,
                "content_snippet": item.content,
                "score": round(float(score_val), 4),
                "vector_score": round(float(v_score), 4) if v_score is not None else None,
                "bm25_score": round(float(b_score), 4) if b_score is not None else None,
                "graph_boost": round(float(graph_boost), 4),
                "status": str(item.status),
            }
        )

    return JSONResponse(
        {
            "query": query,
            "count": len(results),
            "results": results,
        }
    )


def _ensure_static_assets(ui_dir: Path) -> None:
    """Ensure baseline index.html, style.css, and app.js exist in static directory."""
    ui_dir.mkdir(parents=True, exist_ok=True)
    index_file = ui_dir / "index.html"
    if not index_file.exists():
        index_file.write_text(
            "<!DOCTYPE html>\n"
            '<html lang="en">\n'
            "<head>\n"
            '  <meta charset="utf-8" />\n'
            '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
            "  <title>Synapse — Review Cockpit</title>\n"
            '  <link rel="stylesheet" href="/css/style.css" />\n'
            "</head>\n"
            "<body>\n"
            '  <div id="app">\n'
            '    <header class="synapse-header">\n'
            "      <h1>Synapse Cockpit</h1>\n"
            '      <span class="status-indicator">Daemon Ready</span>\n'
            "    </header>\n"
            '    <main id="main-content">\n'
            '      <div id="pending-queue"></div>\n'
            '      <div id="diff-stage"></div>\n'
            '      <div id="graph-panel"></div>\n'
            "    </main>\n"
            "  </div>\n"
            '  <script src="/js/app.js"></script>\n'
            "</body>\n"
            "</html>\n",
            encoding="utf-8",
        )

    css_dir = ui_dir / "css"
    css_dir.mkdir(parents=True, exist_ok=True)
    style_file = css_dir / "style.css"
    if not style_file.exists():
        style_file.write_text(
            ":root {\n"
            "  --bg-primary: #090a0c;\n"
            "  --bg-surface: #121316;\n"
            "  --text-primary: #f4f4f5;\n"
            "  --text-muted: #a1a1aa;\n"
            "  --border-subtle: #27272a;\n"
            "}\n"
            "body {\n"
            "  margin: 0;\n"
            "  padding: 0;\n"
            "  background-color: var(--bg-primary);\n"
            "  color: var(--text-primary);\n"
            '  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;\n'
            "}\n",
            encoding="utf-8",
        )

    js_dir = ui_dir / "js"
    js_dir.mkdir(parents=True, exist_ok=True)
    for script_name, log_name in [
        ("diff.js", "Synapse Diff Viewer initialized."),
        ("conflict.js", "Synapse Conflict Resolver initialized."),
        ("graph.js", "Synapse Graph Explorer initialized."),
        ("ledger.js", "Synapse Session Ledger initialized."),
        ("playground.js", "Synapse Retrieval Playground initialized."),
        ("app.js", "Synapse Cockpit initialized."),
    ]:
        js_file = js_dir / script_name
        if not js_file.exists():
            js_file.write_text(f'console.log("{log_name}");\n', encoding="utf-8")

    headers_file = ui_dir / "_headers"
    if not headers_file.exists():
        headers_lines = [
            "/*",
            f"  Content-Security-Policy: {DEFAULT_SECURITY_HEADERS['Content-Security-Policy']}",
            f"  X-Content-Type-Options: {DEFAULT_SECURITY_HEADERS['X-Content-Type-Options']}",
            f"  X-Frame-Options: {DEFAULT_SECURITY_HEADERS['X-Frame-Options']}",
            f"  Referrer-Policy: {DEFAULT_SECURITY_HEADERS['Referrer-Policy']}",
            f"  Permissions-Policy: {DEFAULT_SECURITY_HEADERS['Permissions-Policy']}",
            (
                "  Cross-Origin-Opener-Policy: "
                f"{DEFAULT_SECURITY_HEADERS['Cross-Origin-Opener-Policy']}"
            ),
            (
                "  Cross-Origin-Resource-Policy: "
                f"{DEFAULT_SECURITY_HEADERS['Cross-Origin-Resource-Policy']}"
            ),
            "",
        ]
        headers_file.write_text("\n".join(headers_lines), encoding="utf-8")

    fonts_dir = ui_dir / "fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)


DEFAULT_SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "font-src 'self'; img-src 'self' data:; "
        "connect-src 'self' http://localhost:* http://127.0.0.1:* "
        "ws://localhost:* ws://127.0.0.1:*; "
        "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": (
        "accelerometer=(), camera=(), geolocation=(), gyroscope=(), "
        "magnetometer=(), microphone=(), payment=(), usb=()"
    ),
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}


def _load_security_headers_from_file(headers_file: Path) -> dict[str, str]:
    """Parse Cloudflare-style _headers file into a header dictionary."""
    headers: dict[str, str] = {}
    if not headers_file.exists():
        return headers
    try:
        content = headers_file.read_text(encoding="utf-8")
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("/*") or line.startswith("#"):
                continue
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip()] = v.strip()
    except Exception as exc:
        logger.warning("Failed to parse headers file %s: %s", headers_file, exc)
    return headers


class SecurityHeadersMiddleware:
    """ASGI Middleware that injects strict Content-Security-Policy and security headers."""

    def __init__(
        self,
        app: Any,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.app = app
        effective = dict(DEFAULT_SECURITY_HEADERS)
        if headers:
            effective.update(headers)
        self.headers = effective

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_wrapper(message: Any) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers", []))
                existing_names = {k.decode("latin1").lower() for k, v in raw_headers}
                for h_name, h_val in self.headers.items():
                    if h_name.lower() not in existing_names:
                        raw_headers.append((h_name.encode("latin1"), h_val.encode("latin1")))
                message["headers"] = raw_headers
            await send(message)

        await self.app(scope, receive, send_wrapper)


def create_ui_app(
    context: ServerContext | None = None,
    vault_path: Path | str | None = None,
    static_dir: Path | str | None = None,
    **extra_config: Any,
) -> Starlette:
    """
    Construct and configure the Starlette application with REST routes, CORS,
    and static file serving.

    Args:
        context: Optional pre-configured ServerContext instance.
        vault_path: Optional vault path override if constructing context.
        static_dir: Optional path override for static assets directory.
        extra_config: Additional configuration arguments for ServerContext.

    Returns:
        Configured Starlette application instance.
    """
    if context is None:
        effective_vault = vault_path or Path.cwd()
        context = ServerContext(vault_path=effective_vault, **extra_config)

    ui_path = Path(static_dir) if static_dir else (Path(__file__).parent / "ui")
    _ensure_static_assets(ui_path)

    file_headers = _load_security_headers_from_file(ui_path / "_headers")

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=[
                "http://localhost",
                "http://127.0.0.1",
                "http://localhost:8765",
                "http://127.0.0.1:8765",
            ],
            allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
            allow_credentials=True,
        ),
        Middleware(SecurityHeadersMiddleware, headers=file_headers),
    ]

    routes: list[Route | Mount] = [
        Route("/api/status", handle_status, methods=["GET"]),
        Route("/api/pending", handle_pending, methods=["GET"]),
        Route("/api/diff", handle_diff, methods=["GET"]),
        Route("/api/merge", handle_merge, methods=["POST"]),
        Route("/api/undo", handle_undo, methods=["POST"]),
        Route("/api/reject", handle_reject, methods=["POST"]),
        Route("/api/resolve_conflict", handle_resolve_conflict, methods=["POST"]),
        Route("/api/graph", handle_graph, methods=["GET"]),
        Route("/api/ledger", handle_ledger, methods=["GET"]),
        Route("/api/search", handle_search, methods=["POST"]),
        Route("/api/query", handle_search, methods=["POST"]),
    ]

    routes.append(
        Mount("/", StaticFiles(directory=str(ui_path.resolve()), html=True), name="static")
    )

    app = Starlette(debug=False, routes=routes, middleware=middleware)
    app.state.context = context
    return app


def run_ui_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    context: ServerContext | None = None,
    vault_path: Path | str | None = None,
    config_path: Path | str | None = None,
    database_dir: Path | str | None = None,
    open_browser: bool = False,
    watch: bool = True,
    force_reindex: bool = False,
    log_file: Path | str | None = None,
    log_level: str = "INFO",
    static_dir: Path | str | None = None,
    **extra_config: Any,
) -> None:
    """
    Launch the Synapse Web Cockpit Uvicorn server and optionally open the browser.

    Args:
        host: Interface address to bind (default: 127.0.0.1).
        port: Port number to bind (default: 8765).
        context: Optional pre-configured ServerContext instance.
        vault_path: Path to Obsidian vault directory override.
        config_path: Path to synapse.yaml configuration file override.
        database_dir: Path to database directory override.
        open_browser: Whether to open default web browser upon launch.
        watch: Whether to run vault filesystem watcher.
        force_reindex: Force reindexing vault on startup.
        log_file: Application log file path.
        log_level: Logging verbosity level.
        static_dir: Static assets directory override.
        extra_config: Additional configuration overrides.
    """
    setup_logging(log_level=log_level, log_file=log_file, log_to_stderr=True)

    if context is None:
        context = ServerContext(
            vault_path=vault_path,
            config_path=config_path,
            database_dir=database_dir,
            **extra_config,
        )

    context.initialize(force_reindex=force_reindex, start_watcher=watch)
    setup_signal_handlers(context)

    app = create_ui_app(context=context, static_dir=static_dir)

    effective_host = host or context.config.host or "127.0.0.1"
    effective_port = port or context.config.port or 8765

    if open_browser:

        def _open_url() -> None:
            time.sleep(0.6)
            url = f"http://{effective_host}:{effective_port}"
            logger.info(f"Opening browser to {url}...")
            try:
                webbrowser.open(url)
            except Exception as e:
                logger.warning(f"Could not open browser automatically: {e}")

        threading.Thread(target=_open_url, daemon=True).start()

    logger.info(
        f"Starting Synapse HTTP Cockpit Daemon on http://{effective_host}:{effective_port}..."
    )
    try:
        uvicorn.run(
            app,
            host=effective_host,
            port=effective_port,
            log_level=log_level.lower(),
        )
    finally:
        context.shutdown()


__all__ = [
    "DEFAULT_SECURITY_HEADERS",
    "SecurityHeadersMiddleware",
    "create_ui_app",
    "handle_diff",
    "handle_graph",
    "handle_ledger",
    "handle_merge",
    "handle_pending",
    "handle_reject",
    "handle_resolve_conflict",
    "handle_search",
    "handle_status",
    "run_ui_server",
]
