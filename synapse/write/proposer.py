"""
Note proposer and staging orchestrator for Synapse.

Coordinates note creation and patching workflows in the isolated shadow worktree,
enforcing path traversal safety, branch-per-session lifecycles, provenance frontmatter
formatting, patch application, and git diff generation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from synapse.indexer.frontmatter import parse_frontmatter
from synapse.storage.graph_store import _normalize_path
from synapse.write.frontmatter_engine import format_agent_note, merge_existing_frontmatter
from synapse.write.git_manager import (
    GitWorktreeManager,
    normalize_branch_component,
)
from synapse.write.patcher import apply_patch
from synapse.write.schema import AgentNoteFrontmatter, generate_note_id

logger = logging.getLogger(__name__)


class ProposerError(Exception):
    """Base exception for all note proposer operations."""


class PathTraversalError(ProposerError, ValueError):
    """Raised when a note path attempts directory traversal outside the vault."""


class NoteNotFoundError(ProposerError, FileNotFoundError):
    """Raised when a target note is not found for editing."""


class NoteProposer:
    """
    Coordinates agent note creation and patching in the isolated shadow Git worktree.

    Ensures that all write operations:
    1. Occur strictly inside `.synapse/worktree` on dedicated session branches
       (`agent/{agent_id}/{session_id}`).
    2. Leave the primary Obsidian vault directory and checked-out branch untouched.
    3. Validate all relative note paths to prevent path traversal attacks.
    4. Automatically format and preserve provenance frontmatter and user Dataview metadata.
    5. Return unified diff previews comparing the session branch against the default branch.
    """

    def __init__(
        self,
        git_manager: GitWorktreeManager | None = None,
        vault_path: Path | str | None = None,
        allow_init: bool = False,
        default_branch: str | None = None,
    ) -> None:
        """
        Initialize NoteProposer with an existing GitWorktreeManager or vault path.

        Args:
            git_manager: Optional pre-configured GitWorktreeManager instance.
            vault_path: Optional path to the Obsidian vault root directory.
            allow_init: If True and initializing git manager, auto-initializes git if needed.
            default_branch: Optional default base branch name (e.g. 'main', 'master').

        Raises:
            ValueError: If neither git_manager nor vault_path is provided.
        """
        if git_manager is not None:
            self._git_manager = git_manager
        elif vault_path is not None:
            self._git_manager = GitWorktreeManager(
                vault_path=vault_path,
                allow_init=allow_init,
                default_branch=default_branch,
            )
        else:
            raise ValueError("Either git_manager or vault_path must be provided to NoteProposer.")

    @property
    def git_manager(self) -> GitWorktreeManager:
        """Return the active GitWorktreeManager instance."""
        return self._git_manager

    @property
    def vault_path(self) -> Path:
        """Return the resolved primary vault path."""
        return self._git_manager.vault_path

    @property
    def worktree_path(self) -> Path:
        """Return the resolved shadow worktree path."""
        return self._git_manager.worktree_path

    def _sanitize_folder(self, folder: str | None) -> str:
        """
        Validate and normalize an optional folder path relative to the vault.

        Raises:
            PathTraversalError: If the folder attempts directory traversal outside the vault.
        """
        if not folder:
            return ""

        raw_str = folder.strip()
        if not raw_str:
            return ""

        vault_dir = self.vault_path.resolve()

        # On Windows and POSIX, paths starting with / or \ or drive letters (C:)
        # target the drive or root filesystem
        if (
            raw_str.startswith("/")
            or raw_str.startswith("\\")
            or (len(raw_str) > 1 and raw_str[1] == ":")
        ):
            target = Path(raw_str).resolve()
        else:
            target = (vault_dir / raw_str).resolve()

        try:
            rel = target.relative_to(vault_dir)
        except ValueError as exc:
            raise PathTraversalError(
                f"Folder path '{folder}' resolves outside the vault directory."
            ) from exc

        return _normalize_path(str(rel))

    def _resolve_target_note_path(
        self,
        note_path: str,
        must_exist: bool = False,
    ) -> str:
        """
        Validate and resolve a relative note path within the vault.

        Args:
            note_path: Relative note path provided by caller.
            must_exist: If True, checks that the file exists in the vault or worktree.

        Returns:
            Normalized relative note path (POSIX format, e.g. 'topics/Architecture.md').

        Raises:
            PathTraversalError: If note_path attempts to escape the vault.
            NoteNotFoundError: If must_exist is True and the note cannot be found.
        """
        if not note_path or not note_path.strip():
            raise PathTraversalError("Note path cannot be empty.")

        raw_str = note_path.strip()
        vault_dir = self.vault_path.resolve()

        if (
            raw_str.startswith("/")
            or raw_str.startswith("\\")
            or (len(raw_str) > 1 and raw_str[1] == ":")
        ):
            target = Path(raw_str).resolve()
        else:
            target = (vault_dir / raw_str).resolve()

        try:
            rel = target.relative_to(vault_dir)
        except ValueError as exc:
            raise PathTraversalError(
                f"Path traversal detected: '{note_path}' resolves outside the vault directory."
            ) from exc

        if target == vault_dir or (target.exists() and target.is_dir()):
            raise NoteNotFoundError(f"Path '{note_path}' is a directory, not a note file.")

        norm_rel = _normalize_path(str(rel))

        if must_exist:
            # Check existence in primary vault or in worktree
            vault_file = vault_dir / norm_rel
            wt_file = self.worktree_path / norm_rel

            if not vault_file.is_file() and not wt_file.is_file():
                # Try appending .md if omitted
                if not norm_rel.endswith(".md"):
                    cand_vault = vault_dir / f"{norm_rel}.md"
                    cand_wt = self.worktree_path / f"{norm_rel}.md"
                    if cand_vault.is_file() or cand_wt.is_file():
                        return f"{norm_rel}.md"
                raise NoteNotFoundError(f"Note '{note_path}' does not exist in vault.")

        return norm_rel

    def propose_capture(
        self,
        title: str,
        content: str,
        reasoning: str,
        tags: list[str] | None = None,
        links: list[str] | None = None,
        agent_id: str = "agent",
        session_id: str = "default",
        folder: str = "",
        confidence: str = "medium",
        what_changed: str | None = None,
    ) -> dict[str, Any]:
        """
        Draft and stage a new note on an isolated session branch in the shadow worktree.

        Args:
            title: Human-readable note title.
            content: Main body content of the note.
            reasoning: Rationale or context for creating this note.
            tags: Optional list of tags.
            links: Optional list of wikilinks or reference targets.
            agent_id: Identifier of the authoring agent.
            session_id: Session identifier.
            folder: Optional subfolder in the vault where the note will reside.
            confidence: Confidence level ('low', 'medium', 'high').
            what_changed: Optional specific delta summary.

        Returns:
            Dictionary with status, branch, note_path, commit_sha, diff_preview, and message.

        Raises:
            ValueError: If title is empty.
            PathTraversalError: If folder attempts directory traversal.
        """
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Note title cannot be empty.")

        clean_agent = normalize_branch_component(agent_id)
        clean_session = normalize_branch_component(session_id)

        # 1. Normalize and validate destination folder
        clean_folder = self._sanitize_folder(folder)

        # 2. Generate unique note filename and relative path
        note_id = generate_note_id(clean_title)
        filename = f"{note_id}.md"
        relative_note_path = f"{clean_folder}/{filename}" if clean_folder else filename
        relative_note_path = _normalize_path(relative_note_path)

        # 3. Ensure session branch exists in shadow worktree (thread-safe critical section)
        with self._git_manager.lock:
            branch_name = self._git_manager.get_or_create_session_branch(clean_agent, clean_session)

            # 4. Construct provenance frontmatter and format note markdown
            frontmatter_meta = AgentNoteFrontmatter(
                id=note_id,
                source_agent=clean_agent,
                source_session=clean_session,
                status="draft",
                confidence=confidence,  # type: ignore[arg-type]
                tags=tags or [],
                links=links or [],
                title=clean_title,
            )
            formatted_markdown = format_agent_note(
                title=clean_title,
                content=content,
                reasoning=reasoning,
                metadata=frontmatter_meta,
                what_changed=what_changed,
            )

            # 5. Write note file into isolated worktree directory
            dest_file = self.worktree_path / relative_note_path
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_text(formatted_markdown, encoding="utf-8")

            # 6. Stage and commit on session branch
            commit_message = f"Capture thought: {clean_title}"
            commit_sha = self._git_manager.stage_and_commit(
                agent_id=clean_agent,
                session_id=clean_session,
                file_path=relative_note_path,
                message=commit_message,
            )

            # 7. Generate unified diff preview comparing session branch against default branch
            diff_preview = self._git_manager.get_branch_diff(
                branch_name=branch_name,
                file_path=relative_note_path,
            )

            return {
                "status": "staged",
                "branch": branch_name,
                "note_path": relative_note_path,
                "commit_sha": commit_sha,
                "diff_preview": diff_preview,
                "message": "Draft staged on agent branch awaiting review.",
            }

    def propose_edit(
        self,
        note_path: str,
        diff_or_patch: str | dict[str, Any] | list[dict[str, Any]],
        reasoning: str,
        agent_id: str = "agent",
        session_id: str = "default",
    ) -> dict[str, Any]:
        """
        Apply a patch to an existing note and stage on an isolated session branch.

        Reads base content from the worktree if previously edited in this session,
        or from the primary vault. Applies the patch, non-destructively merges
        provenance updates into frontmatter, writes to worktree, stages, and commits.

        Args:
            note_path: Relative path of the note to edit.
            diff_or_patch: Patch payload (unified diff string, search/replace blocks, or dict).
            reasoning: Rationale or context for the proposed changes.
            agent_id: Identifier of the authoring agent.
            session_id: Session identifier.

        Returns:
            Dictionary with status, branch, note_path, commit_sha, diff_preview, and message.

        Raises:
            PathTraversalError: If note_path attempts directory traversal.
            NoteNotFoundError: If the note does not exist in the vault.
            PatchError: If patch cannot be parsed or applied.
        """
        clean_agent = normalize_branch_component(agent_id)
        clean_session = normalize_branch_component(session_id)

        # 1. Validate note_path and ensure note exists
        relative_note_path = self._resolve_target_note_path(note_path, must_exist=True)

        with self._git_manager.lock:
            # 2. Ensure session branch is active in shadow worktree
            branch_name = self._git_manager.get_or_create_session_branch(clean_agent, clean_session)

            # 3. Read base content: worktree if already edited in session, else primary vault
            worktree_file = self.worktree_path / relative_note_path
            vault_file = self.vault_path / relative_note_path

            if worktree_file.is_file():
                base_content = worktree_file.read_text(encoding="utf-8")
            elif vault_file.is_file():
                base_content = vault_file.read_text(encoding="utf-8")
            else:
                raise NoteNotFoundError(f"Note '{relative_note_path}' does not exist.")

            # 4. Apply patch via dual-mode patch engine
            patched_content = apply_patch(base_content, diff_or_patch)

            # 5. Non-destructively merge provenance updates into frontmatter
            parsed_meta, _ = parse_frontmatter(patched_content)
            agent_updates: dict[str, Any] = {
                "source_agent": clean_agent,
                "source_session": clean_session,
                "status": "draft",
            }
            if not parsed_meta.id:
                agent_updates["id"] = generate_note_id(Path(relative_note_path).stem)

            final_content = merge_existing_frontmatter(patched_content, agent_updates)

            # 6. Write modified note into isolated worktree directory
            worktree_file.parent.mkdir(parents=True, exist_ok=True)
            worktree_file.write_text(final_content, encoding="utf-8")

            # 7. Stage and commit on session branch
            clean_reasoning = reasoning.strip() or "propose edit"
            commit_message = f"Edit note {relative_note_path}: {clean_reasoning}"
            commit_sha = self._git_manager.stage_and_commit(
                agent_id=clean_agent,
                session_id=clean_session,
                file_path=relative_note_path,
                message=commit_message,
            )

            # 8. Generate unified diff preview comparing session branch against default branch
            diff_preview = self._git_manager.get_branch_diff(
                branch_name=branch_name,
                file_path=relative_note_path,
            )

            return {
                "status": "staged",
                "branch": branch_name,
                "note_path": relative_note_path,
                "commit_sha": commit_sha,
                "diff_preview": diff_preview,
                "message": "Edit staged on agent branch awaiting review.",
            }


# Canonical Aliases
Proposer = NoteProposer
ThoughtProposer = NoteProposer
EditProposer = NoteProposer

__all__ = [
    "NoteProposer",
    "Proposer",
    "ThoughtProposer",
    "EditProposer",
    "ProposerError",
    "PathTraversalError",
    "NoteNotFoundError",
]
