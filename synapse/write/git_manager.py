"""
Git worktree manager for Synapse.

Provisions and manages an isolated shadow git worktree at `.synapse/worktree`,
enabling branch-per-session lifecycles without touching the active vault working directory.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import git

logger = logging.getLogger(__name__)

_vault_locks: dict[str, threading.RLock] = {}
_vault_locks_guard = threading.Lock()


def _get_vault_lock(vault_path: Path) -> threading.RLock:
    """Retrieve or create a reentrant lock mapped to the normalized vault path."""
    key = str(vault_path.resolve())
    with _vault_locks_guard:
        if key not in _vault_locks:
            _vault_locks[key] = threading.RLock()
        return _vault_locks[key]


class GitManagerError(Exception):
    """Base exception for all Synapse git manager operations."""


class VaultNotGitRepositoryError(GitManagerError):
    """Raised when the target vault is not a valid git repository and auto-init is disabled."""


class WorktreeError(GitManagerError):
    """Raised when an operation on the git worktree fails."""


class BranchNotFoundError(GitManagerError):
    """Raised when a requested git branch does not exist."""


class InvalidBranchNameError(GitManagerError):
    """Raised when a generated or provided branch name is invalid."""


class MergeConflictError(GitManagerError):
    """Raised when a session branch cannot be cleanly merged due to conflicts or divergence."""

    def __init__(
        self,
        message: str,
        conflicts: list[dict[str, Any]] | None = None,
        branch: str | None = None,
        base_branch: str | None = None,
    ) -> None:
        super().__init__(message)
        self.conflicts: list[dict[str, Any]] = conflicts or []
        self.branch: str | None = branch
        self.base_branch: str | None = base_branch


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


def normalize_branch_component(component: str) -> str:
    """
    Normalize a string for safe use in a Git branch name component.

    Replaces illegal or problematic characters with hyphens, collapses consecutive
    hyphens, and strips leading/trailing hyphens or dots per git-check-ref-format.
    """
    if not component or not component.strip():
        return "default"

    # Strip leading/trailing whitespace
    cleaned = component.strip()

    # Replace characters illegal in git branch names or inconvenient for paths
    # Git ref restrictions: no '~', '^', ':', '?', '*', '[', '\', '@{', '..', spaces, control chars
    cleaned = re.sub(r"[^a-zA-Z0-9_\-\.]", "-", cleaned)

    # Collapse multiple dots or hyphens
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned)

    # Strip leading/trailing dots, hyphens, and slashes
    cleaned = cleaned.strip("-./")

    # Git ref names cannot end with .lock
    if cleaned.endswith(".lock"):
        cleaned = cleaned[:-5]

    return cleaned or "default"


class GitWorktreeManager:
    """
    Isolated Git worktree and session branch lifecycle manager.

    Ensures that agent capture and edit operations occur in an isolated worktree
    located at `<vault>/.synapse/worktree`, keeping the user's primary Obsidian vault
    clean, unswitched, and safe from merge conflicts.
    """

    def __init__(
        self,
        vault_path: Path | str,
        worktree_path: Path | str | None = None,
        allow_init: bool = False,
        default_branch: str | None = None,
    ) -> None:
        """
        Initialize the GitWorktreeManager for a given vault.

        Args:
            vault_path: Path to the root Obsidian vault directory.
            worktree_path: Optional custom path for the shadow worktree. Defaults to
                `<vault>/.synapse/worktree`.
            allow_init: If True and the vault is not a git repo, automatically initializes git.
                Defaults to False (never auto-init without explicit instruction).
            default_branch: Optional default base branch name (e.g. 'main', 'master').

        Raises:
            VaultNotGitRepositoryError: If vault_path is not a valid git repository and
                allow_init is False.
        """
        self._vault_path = Path(vault_path).expanduser().resolve()
        if not self._vault_path.exists():
            raise VaultNotGitRepositoryError(f"Vault directory does not exist: {self._vault_path}")
        if not self._vault_path.is_dir():
            raise VaultNotGitRepositoryError(f"Vault path is not a directory: {self._vault_path}")

        if worktree_path is not None:
            self._worktree_path = Path(worktree_path).expanduser().resolve()
        else:
            self._worktree_path = (self._vault_path / ".synapse" / "worktree").resolve()

        self._default_branch = default_branch
        self._primary_repo: git.Repo | None = None
        self._worktree_repo: git.Repo | None = None
        self._lock = _get_vault_lock(self._vault_path)

        # Verify or initialize git in primary vault
        self._init_primary_repo(allow_init=allow_init)

        # Ensure .synapse/ is ignored in the primary vault .gitignore
        self.ensure_gitignore()

    @property
    def lock(self) -> threading.RLock:
        """Return the reentrant synchronization lock for this vault's worktree operations."""
        return self._lock

    def _init_primary_repo(self, allow_init: bool = False) -> None:
        """Verify that the vault has a valid git repository or optionally initialize one."""
        git_dir = self._vault_path / ".git"
        if not git_dir.exists():
            if allow_init:
                try:
                    self._primary_repo = git.Repo.init(str(self._vault_path))
                except Exception as e:
                    raise VaultNotGitRepositoryError(
                        f"Failed to initialize git repository at '{self._vault_path}': {e}"
                    ) from e
            else:
                raise VaultNotGitRepositoryError(
                    f"Target vault at '{self._vault_path}' is not a valid git repository "
                    "(.git missing). Synapse requires an existing Git repository to guarantee "
                    "version control and branch isolation. "
                    "Please run 'git init' in your vault first."
                )
        else:
            try:
                self._primary_repo = git.Repo(str(self._vault_path))
            except Exception as e:
                raise VaultNotGitRepositoryError(
                    f"Target vault at '{self._vault_path}' has an invalid git repository: {e}"
                ) from e

    @property
    def vault_path(self) -> Path:
        """Return the resolved primary vault path."""
        return self._vault_path

    @property
    def worktree_path(self) -> Path:
        """Return the resolved shadow worktree path."""
        return self._worktree_path

    @property
    def primary_repo(self) -> git.Repo:
        """Return the GitPython Repo instance for the primary vault."""
        if self._primary_repo is None:
            self._primary_repo = git.Repo(str(self._vault_path))
        return self._primary_repo

    @property
    def worktree_repo(self) -> git.Repo:
        """Return the GitPython Repo instance for the shadow worktree, ensuring it exists."""
        return self.ensure_worktree()

    def ensure_gitignore(self) -> Path:
        """
        Ensure `<vault>/.gitignore` includes the `.synapse/` directory.

        Creates `.gitignore` if missing, or appends `.synapse/` if not present.
        """
        gitignore_path = self._vault_path / ".gitignore"
        synapse_entry = ".synapse/"

        if gitignore_path.exists():
            try:
                content = gitignore_path.read_text(encoding="utf-8")
            except Exception:
                content = ""

            lines = [line.strip() for line in content.splitlines()]
            # Check if any variant of .synapse is already ignored
            has_synapse = any(
                line
                in (
                    ".synapse",
                    ".synapse/",
                    ".synapse/*",
                    ".synapse/**",
                    ".synapse/worktree",
                    ".synapse/worktree/",
                )
                for line in lines
            )
            if not has_synapse:
                new_content = content
                if new_content and not new_content.endswith("\n"):
                    new_content += "\n"
                new_content += f"{synapse_entry}\n"
                gitignore_path.write_text(new_content, encoding="utf-8")
        else:
            gitignore_path.write_text(f"{synapse_entry}\n", encoding="utf-8")

        return gitignore_path

    def has_commits(self) -> bool:
        """Check whether the primary repository has at least one commit."""
        try:
            _ = self.primary_repo.head.commit
            return True
        except (ValueError, git.exc.GitCommandError):
            return False

    def get_default_branch(self) -> str:
        """
        Determine the default base branch of the repository.

        Checks for 'main', 'master', or the current active branch.
        """
        if self._default_branch:
            return self._default_branch

        heads = [h.name for h in self.primary_repo.heads]
        if "main" in heads:
            return "main"
        if "master" in heads:
            return "master"

        try:
            return self.primary_repo.active_branch.name
        except (TypeError, ValueError):
            pass

        if heads:
            return heads[0]

        return "main"

    def ensure_worktree(self, force_repair: bool = False) -> git.Repo:
        """
        Provision or repair the linked git worktree at `<vault>/.synapse/worktree`.

        Handles stale worktree registrations using `git worktree prune`.
        If the worktree directory already exists and is healthy, returns it idempotently.

        Args:
            force_repair: If True, prunes and re-creates the worktree unconditionally.

        Returns:
            git.Repo instance opened on the shadow worktree directory.

        Raises:
            WorktreeError: If provisioning or opening the worktree fails.
        """
        with self._lock:
            # If we already have a cached healthy Repo instance and not forcing repair
            if not force_repair and self._worktree_repo is not None:
                try:
                    # Quick health check
                    _ = self._worktree_repo.git_dir
                    if self._worktree_path.exists():
                        return self._worktree_repo
                except Exception:
                    self._worktree_repo = None

            # Check if the directory exists on disk and is a valid git worktree
            if not force_repair and self._worktree_path.exists():
                try:
                    wt_repo = git.Repo(str(self._worktree_path))
                    # Verify git directory
                    if wt_repo.git_dir:
                        self._worktree_repo = wt_repo
                        return wt_repo
                except (git.exc.InvalidGitRepositoryError, git.exc.NoSuchPathError):
                    # Worktree directory exists but is corrupted or not a valid git worktree
                    pass

            # Cleanup and provision
            self._cleanup_worktree_dir()

            try:
                # Prune any stale worktree registrations in the primary repo
                self.primary_repo.git.worktree("prune")
            except git.exc.GitCommandError as e:
                raise WorktreeError(f"Failed to prune stale git worktrees: {e}") from e

            # Ensure parent directory exists (<vault>/.synapse)
            self._worktree_path.parent.mkdir(parents=True, exist_ok=True)

            try:
                if self.has_commits():
                    # Attach worktree in detached HEAD mode to prevent locking any local branch
                    self.primary_repo.git.worktree(
                        "add",
                        "--detach",
                        str(self._worktree_path),
                    )
                else:
                    # Repo has no commits yet: create worktree with unborn orphan branch
                    self.primary_repo.git.worktree(
                        "add",
                        "--orphan",
                        str(self._worktree_path),
                    )

                wt_repo = git.Repo(str(self._worktree_path))
                self._worktree_repo = wt_repo
                return wt_repo
            except Exception as e:
                raise WorktreeError(
                    f"Failed to create git worktree at '{self._worktree_path}': {e}"
                ) from e

    def _cleanup_worktree_dir(self) -> None:
        """Safely close and remove the worktree directory if it exists."""
        if self._worktree_repo is not None:
            try:
                self._worktree_repo.close()
            except Exception:
                pass
            self._worktree_repo = None

        if self._worktree_path.exists():
            try:
                # Prune first
                try:
                    self.primary_repo.git.worktree("prune")
                except Exception:
                    pass

                def _on_error(func: Callable[..., Any], path: str, exc_info: Any) -> None:
                    # Handle read-only files on Windows
                    try:
                        os.chmod(path, 0o777)
                        func(path)
                    except Exception:
                        pass

                shutil.rmtree(self._worktree_path, onerror=_on_error)
            except Exception as e:
                raise WorktreeError(
                    f"Failed to clean up stale worktree directory '{self._worktree_path}': {e}"
                ) from e

    def format_session_branch_name(self, agent_id: str, session_id: str) -> str:
        """
        Generate a normalized branch name `agent/{agent_id}/{session_id}`.

        Normalizes illegal characters to ensure compliance with Git ref format.
        """
        # Strip optional leading 'agent/' prefix from agent_id to avoid duplication
        raw_agent = agent_id.removeprefix("agent/") if agent_id else ""
        clean_agent = normalize_branch_component(raw_agent)
        clean_session = normalize_branch_component(session_id)

        branch_name = f"agent/{clean_agent}/{clean_session}"
        return branch_name

    def get_or_create_session_branch(self, agent_id: str, session_id: str) -> str:
        """
        Get or create a dedicated session branch inside the isolated worktree.

        Generates branch name `agent/{agent_id}/{session_id}`, bases new branches
        on the default branch (`main` / `master` / current HEAD), and checks out
        the branch inside `<vault>/.synapse/worktree` without modifying the primary
        vault working tree or HEAD.

        Args:
            agent_id: Identifier of the agent (e.g. 'claude', 'researcher').
            session_id: Session identifier.

        Returns:
            The checked-out branch name (e.g. 'agent/claude/sess-123').

        Raises:
            WorktreeError: If checking out or creating the branch fails.
        """
        with self._lock:
            branch_name = self.format_session_branch_name(agent_id, session_id)
            wt_repo = self.ensure_worktree()

            # Check if already checked out in worktree
            try:
                if not wt_repo.head.is_detached and wt_repo.active_branch.name == branch_name:
                    return branch_name
            except (TypeError, ValueError):
                pass

            # Clean any uncommitted or leftover debris before switching branches
            try:
                wt_repo.git.reset("--hard")
            except Exception:
                pass
            try:
                wt_repo.git.clean("-fd")
            except Exception:
                pass

            # Check if the branch already exists in the repository
            existing_branches = [h.name for h in self.primary_repo.heads]

            try:
                if branch_name in existing_branches:
                    # Checkout existing branch in worktree
                    wt_repo.git.checkout(branch_name)
                else:
                    # Create and checkout new branch based on default branch
                    if self.has_commits():
                        base_ref = self.get_default_branch()
                        wt_repo.git.checkout("-b", branch_name, base_ref)
                    else:
                        wt_repo.git.checkout("-b", branch_name)

                return branch_name
            except git.exc.GitCommandError as e:
                raise WorktreeError(
                    f"Failed to checkout session branch '{branch_name}' in worktree: {e}"
                ) from e

    def stage_and_commit(
        self,
        agent_id: str,
        session_id: str,
        file_path: str | Path,
        message: str,
        timestamp: str | None = None,
        author_name: str | None = None,
        author_email: str | None = None,
    ) -> str:
        """
        Stage a file in the worktree and create a structured agent commit.

        Ensures the session branch is active, stages the specified file relative to
        the worktree, records a structured commit with agent authorship and message:
        `[capture] {agent_id} @ {timestamp}: {summary}`, and returns the commit SHA.

        Args:
            agent_id: Identifier of the authoring agent.
            session_id: Session identifier.
            file_path: Path to the modified or created file (relative to worktree/vault,
                or absolute inside worktree/vault).
            message: Commit summary or description.
            timestamp: Optional custom timestamp string. Defaults to UTC ISO string.
            author_name: Optional custom author name. Defaults to agent_id.
            author_email: Optional custom author email. Defaults to `{agent_id}@synapse.local`.

        Returns:
            The 40-character commit hexsha.

        Raises:
            FileNotFoundError: If the target file does not exist in the worktree.
            WorktreeError: If staging or committing fails.
        """
        with self._lock:
            # Ensure session branch is active in worktree
            self.get_or_create_session_branch(agent_id, session_id)
            wt_repo = self.ensure_worktree()

            # Resolve file path relative to worktree
            rel_path = self._resolve_relative_worktree_path(file_path)
            full_worktree_path = self._worktree_path / rel_path

            if not full_worktree_path.exists():
                raise FileNotFoundError(
                    f"File '{rel_path}' does not exist in worktree directory: {self._worktree_path}"
                )

            # Stage file in worktree
            try:
                wt_repo.git.add(rel_path.as_posix())
            except git.exc.GitCommandError as e:
                raise WorktreeError(f"Failed to stage file '{rel_path}' in worktree: {e}") from e

            # Format structured timestamp
            if not timestamp:
                timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

            # Format structured message: [capture] {agent_id} @ {timestamp}: {summary}
            summary = message.strip()
            if summary.startswith("[") and ":" in summary:
                # Already structured
                commit_message = summary
            else:
                commit_message = f"[capture] {agent_id} @ {timestamp}: {summary}"

            # Structured author & committer
            clean_author_name = author_name or agent_id
            clean_author_email = author_email or f"{agent_id}@synapse.local"
            actor = git.Actor(name=clean_author_name, email=clean_author_email)

            # Commit
            try:
                commit = wt_repo.index.commit(
                    commit_message,
                    author=actor,
                    committer=actor,
                )
                return str(commit.hexsha)
            except git.exc.GitCommandError as e:
                stderr = str(e.stderr) if hasattr(e, "stderr") else str(e)
                if "nothing to commit" in stderr or "working tree clean" in stderr:
                    # Return current head commit SHA if already up to date
                    return str(wt_repo.head.commit.hexsha)
                raise WorktreeError(f"Failed to commit staged changes in worktree: {e}") from e

    def _resolve_relative_worktree_path(self, file_path: str | Path) -> Path:
        """Resolve a file path to a normalized relative path inside the worktree."""
        p = Path(file_path)
        if p.is_absolute():
            # Check if inside worktree
            try:
                return p.relative_to(self._worktree_path)
            except ValueError:
                pass
            # Check if inside primary vault
            try:
                return p.relative_to(self._vault_path)
            except ValueError as e:
                raise WorktreeError(
                    f"File path '{file_path}' must be located within vault '{self._vault_path}' "
                    f"or worktree '{self._worktree_path}'."
                ) from e
        return p

    def get_branch_diff(
        self,
        branch_name: str,
        base_branch: str | None = None,
        file_path: str | Path | None = None,
    ) -> str:
        """
        Return the unified diff comparing the session branch to the base branch.

        Args:
            branch_name: The session branch name to inspect.
            base_branch: The base branch to compare against. Defaults to the repository's
                default branch (e.g. 'main' or 'master').
            file_path: Optional path to filter diff for a specific file.

        Returns:
            The raw unified diff string.

        Raises:
            BranchNotFoundError: If branch_name or base_branch cannot be found.
            WorktreeError: If the diff operation fails.
        """
        with self._lock:
            if not base_branch:
                base_branch = self.get_default_branch()

            # Validate that branch_name and base_branch can be resolved
            try:
                self.primary_repo.commit(branch_name)
            except (git.exc.BadName, git.exc.GitCommandError) as e:
                raise BranchNotFoundError(
                    f"Session branch '{branch_name}' not found in repository."
                ) from e

            try:
                self.primary_repo.commit(base_branch)
            except (git.exc.BadName, git.exc.GitCommandError) as e:
                raise BranchNotFoundError(
                    f"Base branch '{base_branch}' not found in repository."
                ) from e

            try:
                args = [base_branch, branch_name]
                if file_path:
                    rel_path = self._resolve_relative_worktree_path(file_path)
                    args.extend(["--", rel_path.as_posix()])

                diff_text = self.primary_repo.git.diff(*args)
                return str(diff_text)
            except git.exc.GitCommandError as e:
                raise WorktreeError(
                    f"Failed to generate git diff between '{base_branch}' and '{branch_name}': {e}"
                ) from e

    def list_session_branches(self, agent_id: str | None = None) -> list[str]:
        """
        List all active session branches in the repository.

        Args:
            agent_id: Optional filter for branches matching `agent/{agent_id}/*`.
        """
        with self._lock:
            prefix = f"agent/{normalize_branch_component(agent_id)}/" if agent_id else "agent/"
            branches = [h.name for h in self.primary_repo.heads if h.name.startswith(prefix)]
            return sorted(branches)

    def get_current_worktree_branch(self) -> str | None:
        """Return the active branch name in the worktree, or None if detached."""
        with self._lock:
            wt_repo = self.ensure_worktree()
            if wt_repo.head.is_detached:
                return None
            try:
                return wt_repo.active_branch.name
            except (TypeError, ValueError):
                return None

    def merge_session_branch(
        self,
        branch_name: str,
        target_branch: str | None = None,
        ff_only: bool = True,
        rebase_if_diverged: bool = False,
    ) -> dict[str, Any]:
        """
        Merge a session branch into the target branch (default branch by default).

        Attempts a fast-forward merge if ff_only=True. If the branch has diverged
        and rebase_if_diverged=True, cleanly rebases the branch onto target_branch
        prior to fast-forwarding. If conflicts or non-fast-forward divergence occur,
        detects conflict hunks without corrupting the working tree and raises
        MergeConflictError.

        Args:
            branch_name: Name of the session branch to merge (e.g. 'agent/claude/sess_1').
            target_branch: Base branch to merge into (defaults to default branch, e.g. 'main').
            ff_only: If True, requires fast-forward merge (default: True).
            rebase_if_diverged: If True, attempts to rebase the branch onto target_branch
                if diverged without conflicting files.

        Returns:
            Dict containing 'status', 'commit', 'prev_commit', 'branch', and 'files_changed'.

        Raises:
            BranchNotFoundError: If branch_name or target_branch is not found.
            MergeConflictError: If merge conflicts occur or fast-forward is not possible.
            WorktreeError: If git operations fail unexpectedly.
        """
        base_branch = target_branch or self.get_default_branch()
        clean_branch = branch_name.strip()

        with self._lock:
            heads = [h.name for h in self.primary_repo.heads]
            if clean_branch not in heads:
                raise BranchNotFoundError(f"Branch '{clean_branch}' not found in repository.")
            if base_branch not in heads:
                raise BranchNotFoundError(f"Base branch '{base_branch}' not found in repository.")

            # Ensure primary repo is checked out on base_branch
            try:
                if self.primary_repo.active_branch.name != base_branch:
                    self.primary_repo.git.checkout(base_branch)
            except Exception:
                try:
                    self.primary_repo.git.checkout(base_branch)
                except Exception as e:
                    raise WorktreeError(
                        f"Failed to checkout base branch '{base_branch}': {e}"
                    ) from e

            prev_head = str(self.primary_repo.head.commit.hexsha)

            # If rebase_if_diverged is requested and base_branch has moved past the branch base
            if rebase_if_diverged:
                try:
                    # Direct fast-forward possible only if base_branch is ancestor of clean_branch
                    base_commit = self.primary_repo.commit(base_branch)
                    branch_commit = self.primary_repo.commit(clean_branch)
                    is_ff_possible = self.primary_repo.is_ancestor(base_commit, branch_commit)
                    if not is_ff_possible:
                        # Ensure worktree does not hold clean_branch checked out before rebasing
                        try:
                            wt_repo = self.ensure_worktree()
                            if (
                                not wt_repo.head.is_detached
                                and wt_repo.active_branch.name == clean_branch
                            ):
                                wt_repo.git.checkout("--detach")
                        except Exception as wt_e:
                            logger.debug(f"Worktree detach check: {wt_e}")

                        # Attempt rebase in primary repo
                        try:
                            self.primary_repo.git.rebase(base_branch, clean_branch)
                        except git.exc.GitCommandError:
                            # Rebase failed due to actual conflict; abort rebase safely
                            try:
                                self.primary_repo.git.rebase("--abort")
                            except Exception:
                                pass
                        finally:
                            try:
                                self.primary_repo.git.checkout(base_branch)
                            except Exception:
                                pass
                except Exception:
                    pass

            try:
                if ff_only:
                    self.primary_repo.git.merge("--ff-only", clean_branch)
                else:
                    self.primary_repo.git.merge(clean_branch)
                new_head = str(self.primary_repo.head.commit.hexsha)

                if prev_head != new_head:
                    changed_names = self.primary_repo.git.diff(
                        "--name-only", prev_head, new_head
                    ).splitlines()
                    changed_files = [f.strip() for f in changed_names if f.strip()]
                else:
                    changed_files = []

                return {
                    "status": "merged",
                    "commit": new_head,
                    "prev_commit": prev_head,
                    "branch": clean_branch,
                    "files_changed": changed_files,
                }
            except git.exc.GitCommandError as merge_err:
                conflicts = _find_conflicts_and_hunks(self.primary_repo, base_branch, clean_branch)
                msg = (
                    "Merge conflict detected or fast-forward merge not possible for "
                    f"'{clean_branch}'."
                )
                raise MergeConflictError(
                    msg,
                    conflicts=conflicts,
                    branch=clean_branch,
                    base_branch=base_branch,
                ) from merge_err

    def close(self) -> None:
        """Close opened GitPython repository handles to release OS locks (critical on Windows)."""
        with self._lock:
            if self._worktree_repo is not None:
                try:
                    self._worktree_repo.close()
                except Exception:
                    pass
                self._worktree_repo = None

            if self._primary_repo is not None:
                try:
                    self._primary_repo.close()
                except Exception:
                    pass
                self._primary_repo = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


# Canonical alias
GitManager = GitWorktreeManager
