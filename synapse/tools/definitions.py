"""
Read-oriented MCP tools implementation for Synapse.

Exposes:
- `search_vault`: Hybrid dense vector + sparse BM25 retrieval with graph re-ranking
  and tag filtering.
- `get_note`: Strict-sandboxed raw note body and frontmatter reading with path traversal defense.
- `get_graph_context`: Topological k-hop expansion around a note with backlinks, outgoing links,
  shared tag connections, and adjacent note summaries.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from synapse.graph.builder import extract_title_from_markdown
from synapse.graph.traverse import expand_subgraph
from synapse.indexer.frontmatter import parse_frontmatter
from synapse.retrieval.hybrid import hybrid_search
from synapse.storage.graph_store import _normalize_path
from synapse.tools.interceptors import audit_logged_execution
from synapse.write.git_manager import (
    GitManagerError,
    VaultNotGitRepositoryError,
    normalize_branch_component,
)
from synapse.write.patcher import PatchError
from synapse.write.proposer import NoteProposer

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

    from synapse.server import ServerContext

logger = logging.getLogger(__name__)


class ToolExecutionError(ToolError):
    """Base exception for Synapse tool execution errors."""


class PathTraversalError(ToolExecutionError, ValueError):
    """Raised when a note path attempts directory traversal outside the configured vault."""


class NoteNotFoundError(ToolExecutionError, FileNotFoundError):
    """Raised when the requested note does not exist in the vault."""


class VaultGitError(ToolExecutionError, VaultNotGitRepositoryError):
    """Raised when git worktree operations fail due to non-git vault or git error."""


class PatchToolError(ToolExecutionError, PatchError):
    """Raised when patch application fails in a write tool."""


# Pydantic Schemas for Tool Inputs and Outputs


class SearchVaultParams(BaseModel):
    """Validated input parameters for search_vault MCP tool."""

    query: str = Field(description="Search query string")
    top_k: int = Field(default=5, ge=1, description="Maximum number of results to return")
    tag_filter: str | None = Field(
        default=None,
        description="Optional tag filter (case-insensitive, '#' optional)",
    )
    include_superseded: bool = Field(
        default=True,
        description="Whether to include superseded notes in results (default True, 70% penalty)",
    )
    as_of: str | None = Field(
        default=None,
        description="Optional ISO timestamp for historical point-in-time search",
    )
    historical: bool = Field(
        default=False,
        description="If True, retrieves historical context without supersession penalty",
    )


class SearchResultItem(BaseModel):
    """Structured result item from hybrid vault search."""

    note_path: str
    header_path: str | None = None
    content_snippet: str
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None
    graph_boost: float = 0.0
    status: str = "draft"


class GetNoteParams(BaseModel):
    """Validated input parameters for get_note MCP tool."""

    note_path: str = Field(description="Relative path of the note within the vault")


class NoteContentResult(BaseModel):
    """Structured note content and metadata result."""

    path: str
    title: str
    frontmatter: dict[str, Any]
    body: str
    mtime: float


class GetGraphContextParams(BaseModel):
    """Validated input parameters for get_graph_context MCP tool."""

    note_path: str = Field(description="Relative path of the seed note")
    depth: int = Field(default=1, ge=1, description="Depth of graph expansion (k-hops, default 1)")


class GraphContextResult(BaseModel):
    """Structured graph context result."""

    note_path: str
    depth: int
    incoming_backlinks: list[dict[str, Any]]
    outgoing_wikilinks: list[dict[str, Any]]
    outgoing_links: list[dict[str, Any]]
    shared_tag_connections: dict[str, list[str]]
    adjacent_note_summaries: list[dict[str, Any]]
    nodes_count: int
    edges_count: int


class CaptureThoughtParams(BaseModel):
    """Validated input parameters for capture_thought MCP write tool."""

    title: str = Field(description="Title of the thought or note to capture")
    content: str = Field(description="Main body content or summary of the thought")
    reasoning: str = Field(description="Agent's reasoning or context for creating this note")
    tags: list[str] = Field(default_factory=list, description="Optional tags for the note")
    links: list[str] = Field(default_factory=list, description="Optional wikilinks or target notes")
    agent_id: str = Field(default="agent", description="Identifier of proposing agent")
    session_id: str = Field(default="default", description="Session ID for branch isolation")
    folder: str = Field(default="", description="Optional subfolder in vault to store note")


class CaptureThoughtResult(BaseModel):
    """Structured result payload from capture_thought MCP tool."""

    status: str = Field(default="staged", description="Staging status (e.g. 'staged')")
    branch: str = Field(description="Git branch name where changes are staged")
    note_path: str = Field(description="Relative path of the created note file")
    commit_sha: str = Field(description="Commit SHA of the staged changes")
    diff_preview: str = Field(description="Unified diff preview comparing branch to base")
    message: str = Field(
        default="Draft staged on agent branch awaiting review.",
        description="Human-readable status message",
    )


class ProposeEditParams(BaseModel):
    """Validated input parameters for propose_edit MCP write tool."""

    note_path: str = Field(description="Relative path of the note to edit in the vault")
    diff_or_patch: str = Field(
        description="Unified diff or search/replace block patch specifying changes"
    )
    reasoning: str = Field(description="Agent's reasoning or justification for the edit")
    agent_id: str = Field(default="agent", description="Identifier of proposing agent")
    session_id: str = Field(default="default", description="Session ID for branch isolation")


class ProposeEditResult(BaseModel):
    """Structured result payload from propose_edit MCP tool."""

    status: str = Field(default="staged", description="Staging status (e.g. 'staged')")
    branch: str = Field(description="Git branch name where changes are staged")
    note_path: str = Field(description="Relative path of the edited note file")
    commit_sha: str = Field(description="Commit SHA of the staged changes")
    diff_preview: str = Field(description="Unified diff preview comparing branch to base")
    message: str = Field(
        default="Edit staged on agent branch awaiting review.",
        description="Human-readable status message",
    )


class ListPendingParams(BaseModel):
    """Validated input parameters for list_pending MCP meta tool."""

    agent_id: str | None = Field(default=None, description="Optional agent ID filter")
    session_id: str | None = Field(default=None, description="Optional session ID filter")


class PendingBranchInfo(BaseModel):
    """Structured information about an unmerged agent session branch awaiting review."""

    branch: str = Field(description="Full git branch name (agent/{agent_id}/{session_id})")
    agent_id: str = Field(description="Agent identifier")
    session_id: str = Field(description="Session identifier")
    author: str = Field(description="Author name and email from tip commit")
    timestamp: str = Field(description="ISO 8601 UTC timestamp of latest commit")
    commit_sha: str = Field(description="40-character commit hexsha")
    commit_message: str = Field(description="Commit message of latest commit")
    modified_files: list[str] = Field(
        default_factory=list, description="List of modified file paths"
    )
    diff_summary: str = Field(description="Diff shortstat or summary of changes")
    files_changed: int = Field(default=0, description="Total number of files changed")
    insertions: int = Field(default=0, description="Total line insertions")
    deletions: int = Field(default=0, description="Total line deletions")


class SessionLogParams(BaseModel):
    """Validated input parameters for session_log MCP meta tool."""

    agent_id: str | None = Field(default=None, description="Optional agent ID filter")
    session_id: str | None = Field(default=None, description="Optional session ID filter")
    limit: int = Field(default=20, ge=1, description="Maximum number of recent events to return")


class SessionLogResult(BaseModel):
    """Structured result payload from session_log MCP meta tool."""

    summary_markdown: str = Field(description="Compact Markdown summary of recent session activity")
    recent_events: list[dict[str, Any]] = Field(
        default_factory=list,
        description="List of raw event records for deep inspection",
    )


# Execution Implementations


@audit_logged_execution("search_vault")
def execute_search_vault(
    context: ServerContext,
    query: str,
    top_k: int = 5,
    tag_filter: str | None = None,
    include_superseded: bool = True,
    as_of: str | datetime | None = None,
    historical: bool = False,
) -> list[dict[str, Any]]:
    """
    Execute hybrid search (dense vector + sparse BM25) with graph re-ranking and tag filtering.

    Args:
        context: Active ServerContext coordinator.
        query: Search query text.
        top_k: Maximum number of ranked results to return.
        tag_filter: Optional tag filter (case-insensitive, '#' optional).
        include_superseded: Whether to include superseded notes (default True, 70% penalty).
        as_of: Optional ISO timestamp or datetime for point-in-time search without penalty.
        historical: If True, retrieves historical context without supersession penalty.

    Returns:
        List of structured result dicts containing: note_path, header_path, content_snippet,
        score, vector_score, bm25_score, graph_boost, and status.
    """
    if not query or not query.strip() or top_k <= 0:
        return []

    clean_tag = (
        tag_filter.strip().lstrip("#").lower() if tag_filter and tag_filter.strip() else None
    )

    # Fetch larger candidate pool if tag filter is active to ensure top_k matches can be found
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

    filtered: list[Any] = []
    for c in candidates:
        if clean_tag:
            # Check candidate chunk tags
            c_tags = [t.strip().lstrip("#").lower() for t in getattr(c, "tags", [])]
            match = clean_tag in c_tags

            # If not in chunk tags, check SQLite graph store node tags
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

        res_item = SearchResultItem(
            note_path=item.note_path,
            header_path=item.header_path,
            content_snippet=item.content,
            score=round(float(score_val), 4),
            vector_score=round(float(v_score), 4) if v_score is not None else None,
            bm25_score=round(float(b_score), 4) if b_score is not None else None,
            graph_boost=round(float(graph_boost), 4),
            status=str(item.status),
        )
        results.append(res_item.model_dump())

    return results


def _resolve_note_file(vault_path: Path, note_path: str) -> tuple[Path, str]:
    """
    Validate and resolve note_path inside vault_path.

    Raises:
        PathTraversalError: If note_path attempts to escape the vault directory.
        NoteNotFoundError: If the note file does not exist.
    """
    if not note_path or not note_path.strip():
        raise PathTraversalError("Note path cannot be empty.")

    vault_dir = vault_path.resolve()
    raw_p = Path(note_path)

    if raw_p.is_absolute():
        target = raw_p.resolve()
    else:
        target = (vault_dir / raw_p).resolve()

    # Path traversal check
    try:
        rel = target.relative_to(vault_dir)
    except ValueError as err:
        raise PathTraversalError(
            f"Path traversal detected: '{note_path}' resolves outside the vault directory."
        ) from err

    # Prevent accessing vault directory root as a note
    if target == vault_dir or target.is_dir():
        raise NoteNotFoundError(f"Path '{note_path}' is a directory, not a note file.")

    # If file doesn't exist, try appending .md extension
    if not target.is_file() and not target.name.endswith(".md"):
        candidate_md = target.with_suffix(".md")
        if candidate_md.is_file():
            target = candidate_md
            rel = target.relative_to(vault_dir)

    if not target.is_file():
        raise NoteNotFoundError(f"Note '{note_path}' does not exist in vault.")

    norm_rel = _normalize_path(str(rel))
    return target, norm_rel


@audit_logged_execution("get_note")
def execute_get_note(
    context: ServerContext,
    note_path: str,
) -> dict[str, Any]:
    """
    Read raw markdown and parsed frontmatter for a note within the configured vault.

    Guarantees strict path traversal validation and returns structured note information.

    Args:
        context: Active ServerContext coordinator.
        note_path: Relative path to note file in vault.

    Returns:
        Dict with path, title, frontmatter, body, and file mtime.
    """
    target_file, norm_rel = _resolve_note_file(context.vault_path, note_path)

    try:
        content = target_file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = target_file.read_text(encoding="utf-8", errors="replace")

    stat = target_file.stat()
    mtime = float(stat.st_mtime)

    metadata, body = parse_frontmatter(content)
    title = metadata.title or extract_title_from_markdown(content) or target_file.stem
    fm_dict = metadata.model_dump(mode="json")

    result = NoteContentResult(
        path=norm_rel,
        title=title,
        frontmatter=fm_dict,
        body=body,
        mtime=mtime,
    )
    return result.model_dump()


@audit_logged_execution("get_graph_context")
def execute_get_graph_context(
    context: ServerContext,
    note_path: str,
    depth: int = 1,
) -> dict[str, Any]:
    """
    Perform topological k-hop expansion around a note to retrieve graph context.

    Returns incoming backlinks, outgoing wikilinks, shared tag connections, and
    adjacent note summaries.

    Args:
        context: Active ServerContext coordinator.
        note_path: Relative path of the seed note.
        depth: Number of hops to traverse in the graph (default: 1).

    Returns:
        Dict with note_path, depth, incoming_backlinks, outgoing_wikilinks,
        shared_tag_connections, adjacent_note_summaries, nodes_count, edges_count.
    """
    if not note_path or not note_path.strip():
        raise PathTraversalError("Note path cannot be empty.")

    vault_dir = context.vault_path.resolve()
    raw_p = Path(note_path)
    if raw_p.is_absolute():
        target = raw_p.resolve()
    else:
        target = (vault_dir / raw_p).resolve()

    # Traversal attack check
    try:
        rel = target.relative_to(vault_dir)
    except ValueError as err:
        raise PathTraversalError(
            f"Path traversal detected: '{note_path}' resolves outside the vault directory."
        ) from err

    norm_path = _normalize_path(str(rel))
    if not norm_path.endswith(".md"):
        candidate_md = vault_dir / f"{norm_path}.md"
        if candidate_md.is_file():
            norm_path = f"{norm_path}.md"

    # Check note existence (either file exists or node exists in graph store)
    file_exists = (vault_dir / norm_path).is_file()
    node_exists = (
        context.graph_store.get_node(norm_path) is not None if context.graph_store else False
    )

    if not file_exists and not node_exists:
        raise NoteNotFoundError(f"Note '{note_path}' does not exist in vault or graph store.")

    effective_depth = max(1, int(depth))

    subgraph = expand_subgraph(
        graph_store=context.graph_store,
        seed_notes=[norm_path],
        max_depth=effective_depth,
        direction="both",
        include_unresolved=True,
        edge_types=None,  # Expand all edges (wikilinks, tags)
    )

    # Incoming backlinks pointing to this note
    incoming_edges = subgraph.get_incoming_edges(norm_path)
    incoming_backlinks = [
        {
            "source": e.source_id,
            "source_path": e.source_id,
            "context_snippet": e.context_snippet,
            "weight": e.weight,
        }
        for e in incoming_edges
        if e.type == "wikilink"
    ]

    # Outgoing wikilinks from this note
    outgoing_edges = subgraph.get_outgoing_edges(norm_path)
    outgoing_wikilinks = [
        {
            "target": e.target_id,
            "target_path": e.target_id,
            "context_snippet": e.context_snippet,
            "weight": e.weight,
        }
        for e in outgoing_edges
        if e.type == "wikilink"
    ]

    # Shared tag connections: find tags of the current note and other notes sharing them
    seed_node = subgraph.get_node(norm_path) or (
        context.graph_store.get_node(norm_path) if context.graph_store else None
    )
    raw_tags = seed_node.tags if seed_node else []
    clean_tags = [t.strip().lstrip("#") for t in raw_tags if t and t.strip()]

    shared_tag_connections: dict[str, list[str]] = {}
    if context.graph_store:
        for tag in clean_tags:
            notes_with_tag = context.graph_store.get_notes_for_tag(tag)
            shared_notes = sorted(n.id for n in notes_with_tag if n.id != norm_path)
            shared_tag_connections[tag] = shared_notes

    # Adjacent note summaries
    adjacent_summaries: list[dict[str, Any]] = []
    for node in subgraph.nodes:
        if node.id == norm_path:
            continue
        summary_item = {
            "note_path": node.path or node.id,
            "title": node.title,
            "status": node.status,
            "tags": node.tags,
            "mtime": node.mtime,
            "node_type": getattr(node, "node_type", "note"),
        }
        adjacent_summaries.append(summary_item)

    result = GraphContextResult(
        note_path=norm_path,
        depth=effective_depth,
        incoming_backlinks=incoming_backlinks,
        outgoing_wikilinks=outgoing_wikilinks,
        outgoing_links=outgoing_wikilinks,
        shared_tag_connections=shared_tag_connections,
        adjacent_note_summaries=adjacent_summaries,
        nodes_count=len(subgraph.nodes),
        edges_count=len(subgraph.edges),
    )
    return result.model_dump()


@audit_logged_execution("capture_thought")
def execute_capture_thought(
    context: ServerContext,
    title: str,
    content: str,
    reasoning: str,
    tags: list[str] | None = None,
    links: list[str] | None = None,
    agent_id: str = "agent",
    session_id: str = "default",
    folder: str = "",
) -> dict[str, Any]:
    """
    Execute capture_thought: stage a new atomic note on an isolated agent git branch.

    Args:
        context: Active ServerContext coordinator.
        title: Note title.
        content: Main body content.
        reasoning: Agent's rationale for capturing this thought.
        tags: Optional tags list.
        links: Optional wikilinks list.
        agent_id: Identifier of the proposing agent.
        session_id: Session identifier.
        folder: Optional vault subfolder.

    Returns:
        Structured result dict matching CaptureThoughtResult.
    """
    git_mgr = context.git_manager
    if git_mgr is None:
        try:
            git_mgr = context.get_git_manager()
        except VaultNotGitRepositoryError as e:
            raise VaultGitError(str(e)) from e
        except Exception as e:
            raise VaultGitError(f"Failed to access Git worktree manager: {e}") from e

    proposer = NoteProposer(git_manager=git_mgr)
    try:
        result = proposer.propose_capture(
            title=title,
            content=content,
            reasoning=reasoning,
            tags=tags,
            links=links,
            agent_id=agent_id,
            session_id=session_id,
            folder=folder,
        )
        return CaptureThoughtResult(**result).model_dump()
    except (PathTraversalError, ValueError) as e:
        if isinstance(e, ToolExecutionError):
            raise
        raise PathTraversalError(str(e)) from e
    except VaultNotGitRepositoryError as e:
        if isinstance(e, ToolExecutionError):
            raise
        raise VaultGitError(str(e)) from e
    except GitManagerError as e:
        raise ToolExecutionError(f"Git operation failed: {e}") from e


@audit_logged_execution("propose_edit")
def execute_propose_edit(
    context: ServerContext,
    note_path: str,
    diff_or_patch: str | dict[str, Any] | list[dict[str, Any]],
    reasoning: str,
    agent_id: str = "agent",
    session_id: str = "default",
) -> dict[str, Any]:
    """
    Execute propose_edit: apply patch and stage edit on an isolated agent git branch.

    Args:
        context: Active ServerContext coordinator.
        note_path: Relative path of the note to edit.
        diff_or_patch: Unified diff or search/replace blocks or structured dict.
        reasoning: Agent's rationale for proposing this edit.
        agent_id: Identifier of the proposing agent.
        session_id: Session identifier.

    Returns:
        Structured result dict matching ProposeEditResult.
    """
    git_mgr = context.git_manager
    if git_mgr is None:
        try:
            git_mgr = context.get_git_manager()
        except VaultNotGitRepositoryError as e:
            raise VaultGitError(str(e)) from e
        except Exception as e:
            raise VaultGitError(f"Failed to access Git worktree manager: {e}") from e

    proposer = NoteProposer(git_manager=git_mgr)
    try:
        result = proposer.propose_edit(
            note_path=note_path,
            diff_or_patch=diff_or_patch,
            reasoning=reasoning,
            agent_id=agent_id,
            session_id=session_id,
        )
        return ProposeEditResult(**result).model_dump()
    except (PathTraversalError, ValueError) as e:
        if isinstance(e, ToolExecutionError):
            raise
        raise PathTraversalError(str(e)) from e
    except (NoteNotFoundError, FileNotFoundError) as e:
        if isinstance(e, ToolExecutionError):
            raise
        raise NoteNotFoundError(str(e)) from e
    except PatchError as e:
        if isinstance(e, ToolExecutionError):
            raise
        raise PatchToolError(str(e)) from e
    except VaultNotGitRepositoryError as e:
        if isinstance(e, ToolExecutionError):
            raise
        raise VaultGitError(str(e)) from e
    except GitManagerError as e:
        raise ToolExecutionError(f"Git operation failed: {e}") from e


@audit_logged_execution("list_pending")
def execute_list_pending(
    context: ServerContext,
    agent_id: str | None = None,
    session_id: str | None = None,
) -> list[dict[str, Any]]:
    """
    List all active unmerged agent session branches awaiting review in the shadow worktree.

    Args:
        context: Active ServerContext coordinator.
        agent_id: Optional filter for branches created by a specific agent.
        session_id: Optional filter for branches from a specific session.

    Returns:
        Structured list of dictionaries matching PendingBranchInfo.
    """
    git_mgr = context.git_manager
    if git_mgr is None:
        try:
            git_mgr = context.get_git_manager()
        except VaultNotGitRepositoryError as e:
            raise VaultGitError(str(e)) from e
        except Exception as e:
            raise VaultGitError(f"Failed to access Git worktree manager: {e}") from e

    if not git_mgr.has_commits():
        return []

    base_branch = git_mgr.get_default_branch()
    try:
        base_commit = git_mgr.primary_repo.commit(base_branch)
    except Exception as e:
        logger.warning("Could not resolve base branch '%s': %s", base_branch, e)
        return []

    candidate_branches = git_mgr.list_session_branches(agent_id=agent_id)
    pending_list: list[dict[str, Any]] = []

    for branch_name in candidate_branches:
        parts = branch_name.split("/")
        if len(parts) < 3 or parts[0] != "agent":
            continue

        b_agent_id = parts[1]
        b_session_id = "/".join(parts[2:])

        if agent_id is not None:
            norm_agent = normalize_branch_component(agent_id)
            if b_agent_id != norm_agent and b_agent_id != agent_id:
                continue

        if session_id is not None:
            norm_session = normalize_branch_component(session_id)
            if b_session_id != norm_session and b_session_id != session_id:
                continue

        try:
            branch_commit = git_mgr.primary_repo.commit(branch_name)
        except Exception as e:
            logger.warning("Could not resolve branch '%s': %s", branch_name, e)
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
        except Exception as e:
            logger.warning("Failed to get modified files for %s: %s", branch_name, e)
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
        except Exception as e:
            logger.warning("Failed to get diff stats for %s: %s", branch_name, e)
            fc = len(modified_files)
            f_str = f"{fc} file changed" if fc == 1 else f"{fc} files changed"
            diff_summary = f"{f_str}, {insertions} insertions(+), {deletions} deletions(-)"

        author_name = branch_commit.author.name or b_agent_id
        author_email = branch_commit.author.email
        author_str = f"{author_name} <{author_email}>" if author_email else author_name

        dt = branch_commit.authored_datetime
        if dt.tzinfo is None:
            ts_str = dt.replace(tzinfo=UTC).isoformat()
        else:
            ts_str = dt.astimezone(UTC).isoformat()

        raw_msg = branch_commit.message
        if isinstance(raw_msg, bytes):
            commit_msg_str = raw_msg.decode("utf-8", errors="replace").strip()
        else:
            commit_msg_str = str(raw_msg or "").strip()

        info = PendingBranchInfo(
            branch=branch_name,
            agent_id=b_agent_id,
            session_id=b_session_id,
            author=author_str,
            timestamp=ts_str,
            commit_sha=branch_commit.hexsha,
            commit_message=commit_msg_str,
            modified_files=modified_files,
            diff_summary=diff_summary,
            files_changed=len(modified_files),
            insertions=insertions,
            deletions=deletions,
        )
        pending_list.append(info.model_dump())

    return pending_list


@audit_logged_execution("session_log")
def execute_session_log(
    context: ServerContext,
    agent_id: str | None = None,
    session_id: str | None = None,
    limit: int = 20,
    window_hours: int = 24,
) -> dict[str, Any]:
    """
    Execute session_log: compile context brief and retrieve recent ledger events.

    Args:
        context: Active ServerContext coordinator.
        agent_id: Optional agent ID filter.
        session_id: Optional session ID filter.
        limit: Maximum number of recent events to return (default: 20).
        window_hours: Time window in hours for context brief (default: 24).

    Returns:
        Structured result dict matching SessionLogResult.
    """
    from synapse.ledger.summarizer import generate_context_brief

    summary_markdown = generate_context_brief(
        agent_id=agent_id,
        session_id=session_id,
        window_hours=window_hours,
        max_events=limit,
        ledger=context.ledger,
        git_manager=context.git_manager,
    )

    events = context.ledger.get_latest_events(
        agent_id=agent_id,
        session_id=session_id,
        limit=limit,
        chronological=True,
        include_archived=True,
    )
    raw_events = [ev.model_dump(mode="json") for ev in events]

    result = SessionLogResult(
        summary_markdown=summary_markdown,
        recent_events=raw_events,
    )
    return result.model_dump()


# Context Management and Tool Registration


_current_context: ServerContext | None = None


def set_current_context(context: ServerContext | None) -> None:
    """Set the module-level active ServerContext for standalone tool invocations."""
    global _current_context
    _current_context = context


def get_current_context() -> ServerContext | None:
    """Get the module-level active ServerContext."""
    return _current_context


def _resolve_context(server: Any = None, context: ServerContext | None = None) -> ServerContext:
    """Resolve active ServerContext from parameters, server attributes, or global context."""
    if context is not None:
        return context
    if server is not None:
        server_ctx = getattr(server, "_synapse_context", None)
        if server_ctx is not None:
            return server_ctx  # type: ignore[no-any-return]
    if _current_context is not None:
        return _current_context
    raise RuntimeError("No active ServerContext available for Synapse read tools.")


def register_read_tools(server: MCPServer, context: ServerContext | None = None) -> None:
    """
    Attach read-oriented MCP tools (search_vault, get_note, get_graph_context) to an MCPServer.

    Args:
        server: FastMCP / MCPServer instance to register tools on.
        context: Optional ServerContext instance coordinating application state.
    """
    if context is not None:
        cast(Any, server)._synapse_context = context
        set_current_context(context)

    # Avoid duplicate tool registrations on the same MCPServer
    if getattr(server, "_synapse_read_tools_registered", False):
        return

    @server.tool(
        name="search_vault",
        description=(
            "Execute hybrid retrieval (dense vector similarity + sparse BM25 keyword matching) "
            "with topological graph centrality re-ranking over notes in the Obsidian vault. "
            "Optionally filters candidates by note tag (case-insensitive, '#' optional), "
            "and supports temporal queries (include_superseded, as_of, historical)."
        ),
    )
    def search_vault_tool(
        query: str,
        top_k: int = 5,
        tag_filter: str | None = None,
        include_superseded: bool = True,
        as_of: str | None = None,
        historical: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Search Obsidian vault notes using hybrid semantic and lexical retrieval.

        Args:
            query: Search query text.
            top_k: Maximum number of ranked results to return (default: 5).
            tag_filter: Optional tag filter (e.g. 'project/synapse' or '#backend').
            include_superseded: Whether to include superseded notes (default: True).
            as_of: Optional ISO timestamp for historical point-in-time search.
            historical: If True, retrieves historical context without supersession penalty.

        Returns:
            List of result dicts with note_path, header_path, content_snippet, score,
            vector_score, bm25_score, graph_boost, and status.
        """
        ctx = _resolve_context(server, context)
        return execute_search_vault(
            ctx,
            query=query,
            top_k=top_k,
            tag_filter=tag_filter,
            include_superseded=include_superseded,
            as_of=as_of,
            historical=historical,
        )

    @server.tool(
        name="get_note",
        description=(
            "Read raw markdown content and parsed frontmatter for a specific note in the vault. "
            "Strictly validates the note path to prevent path traversal attacks."
        ),
    )
    def get_note_tool(
        note_path: str,
    ) -> dict[str, Any]:
        """
        Retrieve note content, metadata, and body from the vault.

        Args:
            note_path: Relative path to the markdown note file (e.g. 'Concepts/Architecture.md').

        Returns:
            Dictionary containing path, title, frontmatter, body, and file mtime.
        """
        ctx = _resolve_context(server, context)
        return execute_get_note(ctx, note_path=note_path)

    @server.tool(
        name="get_graph_context",
        description=(
            "Expand the topological knowledge graph around a note up to k hops. "
            "Returns incoming backlinks, outgoing wikilinks, shared tag connections, "
            "and adjacent note summaries."
        ),
    )
    def get_graph_context_tool(
        note_path: str,
        depth: int = 1,
    ) -> dict[str, Any]:
        """
        Retrieve topological graph neighborhood and connections around a note.

        Args:
            note_path: Relative path of the origin seed note.
            depth: Number of hops to traverse in the graph (default: 1).

        Returns:
            Dictionary with incoming_backlinks, outgoing_wikilinks, shared_tag_connections,
            and adjacent_note_summaries.
        """
        ctx = _resolve_context(server, context)
        return execute_get_graph_context(ctx, note_path=note_path, depth=depth)

    cast(Any, server)._synapse_read_tools_registered = True


def register_write_tools(server: MCPServer, context: ServerContext | None = None) -> None:
    """
    Attach write-oriented MCP tools (capture_thought, propose_edit) to an MCPServer.

    Args:
        server: FastMCP / MCPServer instance to register tools on.
        context: Optional ServerContext instance coordinating application state.
    """
    if context is not None:
        cast(Any, server)._synapse_context = context
        set_current_context(context)

    # Avoid duplicate tool registrations on the same MCPServer
    if getattr(server, "_synapse_write_tools_registered", False):
        return

    @server.tool(
        name="capture_thought",
        description=(
            "Capture a new atomic thought, finding, or concept as an Obsidian markdown note. "
            "Stages the new note on an isolated session branch in the shadow git worktree "
            "without modifying the user's primary vault branch or working directory, returning "
            "a structured diff preview and commit metadata."
        ),
    )
    def capture_thought_tool(
        title: str,
        content: str,
        reasoning: str,
        tags: list[str] | None = None,
        links: list[str] | None = None,
        agent_id: str = "agent",
        session_id: str = "default",
        folder: str = "",
    ) -> dict[str, Any]:
        """
        Capture and stage a new note on an isolated agent git branch.

        Args:
            title: Human-readable note title.
            content: Main body content of the note.
            reasoning: Rationale or context for creating this note.
            tags: Optional list of tags.
            links: Optional list of wikilinks or reference targets.
            agent_id: Identifier of the proposing agent (default: 'agent').
            session_id: Session identifier for branch isolation (default: 'default').
            folder: Optional subfolder in the vault where the note will reside.

        Returns:
            Dictionary containing status, branch, note_path, commit_sha, diff_preview, and message.
        """
        ctx = _resolve_context(server, context)
        return execute_capture_thought(
            ctx,
            title=title,
            content=content,
            reasoning=reasoning,
            tags=tags or [],
            links=links or [],
            agent_id=agent_id,
            session_id=session_id,
            folder=folder,
        )

    @server.tool(
        name="propose_edit",
        description=(
            "Propose modifications to an existing vault note using a unified diff or "
            "search/replace block patch. Stages the patch non-destructively on an isolated "
            "agent session branch in the shadow git worktree, preserving user frontmatter "
            "and returning a structured diff preview."
        ),
    )
    def propose_edit_tool(
        note_path: str,
        diff_or_patch: str,
        reasoning: str,
        agent_id: str = "agent",
        session_id: str = "default",
    ) -> dict[str, Any]:
        """
        Propose and stage an edit to an existing note on an isolated agent git branch.

        Args:
            note_path: Relative path of the note to edit in the vault.
            diff_or_patch: Unified diff or search/replace block patch specifying changes.
            reasoning: Agent's reasoning or justification for the edit.
            agent_id: Identifier of the proposing agent (default: 'agent').
            session_id: Session identifier for branch isolation (default: 'default').

        Returns:
            Dictionary containing status, branch, note_path, commit_sha, diff_preview, and message.
        """
        ctx = _resolve_context(server, context)
        return execute_propose_edit(
            ctx,
            note_path=note_path,
            diff_or_patch=diff_or_patch,
            reasoning=reasoning,
            agent_id=agent_id,
            session_id=session_id,
        )

    cast(Any, server)._synapse_write_tools_registered = True


def register_meta_tools(server: MCPServer, context: ServerContext | None = None) -> None:
    """
    Attach meta MCP tools (list_pending, session_log) to an MCPServer.

    Args:
        server: FastMCP / MCPServer instance to register tools on.
        context: Optional ServerContext instance coordinating application state.
    """
    if context is not None:
        cast(Any, server)._synapse_context = context
        set_current_context(context)

    # Avoid duplicate tool registrations on the same MCPServer
    if getattr(server, "_synapse_meta_tools_registered", False):
        return

    @server.tool(
        name="list_pending",
        description=(
            "List unmerged agent session branches awaiting human review in the vault. "
            "Returns structured branch metadata including author, timestamp, modified files, "
            "and diff statistics."
        ),
    )
    def list_pending_tool(
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        List unmerged agent session branches in the shadow worktree awaiting review.

        Args:
            agent_id: Optional filter for branches created by a specific agent.
            session_id: Optional filter for branches from a specific session.

        Returns:
            List of dictionaries with branch, agent_id, session_id, author, timestamp,
            commit_sha, commit_message, modified_files, diff_summary, files_changed,
            insertions, and deletions.
        """
        ctx = _resolve_context(server, context)
        return execute_list_pending(ctx, agent_id=agent_id, session_id=session_id)

    @server.tool(
        name="session_log",
        description=(
            "Retrieve session ledger activity and cold-start context brief. "
            "Returns a compact Markdown overview (<500 tokens) and recent granular event records "
            "for deep operational inspection."
        ),
    )
    def session_log_tool(
        agent_id: str | None = None,
        session_id: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """
        Retrieve session activity summary and recent raw event history.

        Args:
            agent_id: Optional filter for events by a specific agent.
            session_id: Optional filter for events from a specific session.
            limit: Maximum number of recent events to return (default: 20).

        Returns:
            Dictionary containing summary_markdown and recent_events list.
        """
        ctx = _resolve_context(server, context)
        return execute_session_log(ctx, agent_id=agent_id, session_id=session_id, limit=limit)

    cast(Any, server)._synapse_meta_tools_registered = True


# Standalone / direct call wrappers


def search_vault(
    query: str,
    top_k: int = 5,
    tag_filter: str | None = None,
    include_superseded: bool = True,
    as_of: str | datetime | None = None,
    historical: bool = False,
    context: ServerContext | None = None,
) -> list[dict[str, Any]]:
    """Standalone/direct invocation of search_vault."""
    ctx = _resolve_context(context=context)
    return execute_search_vault(
        ctx,
        query=query,
        top_k=top_k,
        tag_filter=tag_filter,
        include_superseded=include_superseded,
        as_of=as_of,
        historical=historical,
    )


def get_note(
    note_path: str,
    context: ServerContext | None = None,
) -> dict[str, Any]:
    """Standalone/direct invocation of get_note."""
    ctx = _resolve_context(context=context)
    return execute_get_note(ctx, note_path=note_path)


def get_graph_context(
    note_path: str,
    depth: int = 1,
    context: ServerContext | None = None,
) -> dict[str, Any]:
    """Standalone/direct invocation of get_graph_context."""
    ctx = _resolve_context(context=context)
    return execute_get_graph_context(ctx, note_path=note_path, depth=depth)


def capture_thought(
    title: str,
    content: str,
    reasoning: str,
    tags: list[str] | None = None,
    links: list[str] | None = None,
    agent_id: str = "agent",
    session_id: str = "default",
    folder: str = "",
    context: ServerContext | None = None,
) -> dict[str, Any]:
    """Standalone/direct invocation of capture_thought."""
    ctx = _resolve_context(context=context)
    return execute_capture_thought(
        ctx,
        title=title,
        content=content,
        reasoning=reasoning,
        tags=tags or [],
        links=links or [],
        agent_id=agent_id,
        session_id=session_id,
        folder=folder,
    )


def propose_edit(
    note_path: str,
    diff_or_patch: str | dict[str, Any] | list[dict[str, Any]],
    reasoning: str,
    agent_id: str = "agent",
    session_id: str = "default",
    context: ServerContext | None = None,
) -> dict[str, Any]:
    """Standalone/direct invocation of propose_edit."""
    ctx = _resolve_context(context=context)
    return execute_propose_edit(
        ctx,
        note_path=note_path,
        diff_or_patch=diff_or_patch,
        reasoning=reasoning,
        agent_id=agent_id,
        session_id=session_id,
    )


def list_pending(
    agent_id: str | None = None,
    session_id: str | None = None,
    context: ServerContext | None = None,
) -> list[dict[str, Any]]:
    """Standalone/direct invocation of list_pending."""
    ctx = _resolve_context(context=context)
    return execute_list_pending(ctx, agent_id=agent_id, session_id=session_id)


def session_log(
    agent_id: str | None = None,
    session_id: str | None = None,
    limit: int = 20,
    context: ServerContext | None = None,
) -> dict[str, Any]:
    """Standalone/direct invocation of session_log."""
    ctx = _resolve_context(context=context)
    return execute_session_log(ctx, agent_id=agent_id, session_id=session_id, limit=limit)


__all__ = [
    "CaptureThoughtParams",
    "CaptureThoughtResult",
    "GetGraphContextParams",
    "GetNoteParams",
    "GraphContextResult",
    "ListPendingParams",
    "NoteContentResult",
    "NoteNotFoundError",
    "PatchToolError",
    "PathTraversalError",
    "PendingBranchInfo",
    "ProposeEditParams",
    "ProposeEditResult",
    "SearchResultItem",
    "SearchVaultParams",
    "SessionLogParams",
    "SessionLogResult",
    "ToolExecutionError",
    "VaultGitError",
    "capture_thought",
    "execute_capture_thought",
    "execute_get_graph_context",
    "execute_get_note",
    "execute_list_pending",
    "execute_propose_edit",
    "execute_search_vault",
    "execute_session_log",
    "get_current_context",
    "get_graph_context",
    "get_note",
    "list_pending",
    "propose_edit",
    "register_meta_tools",
    "register_read_tools",
    "register_write_tools",
    "search_vault",
    "session_log",
    "set_current_context",
]
