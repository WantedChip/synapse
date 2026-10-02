"""
Unit tests for GitWorktreeManager, branch isolation, and worktree lifecycle.
"""

from __future__ import annotations

from pathlib import Path

import git
import pytest

from synapse.write.git_manager import (
    BranchNotFoundError,
    GitManager,
    GitWorktreeManager,
    VaultNotGitRepositoryError,
    WorktreeError,
    normalize_branch_component,
)


@pytest.fixture
def mock_vault(tmp_path: Path) -> Path:
    """Create a temporary initialized Git repository with an initial commit on main."""
    vault_path = tmp_path / "test_vault"
    vault_path.mkdir(parents=True, exist_ok=True)

    repo = git.Repo.init(str(vault_path))
    # Configure author info in mock repo for deterministic commits
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test Vault User")
        config.set_value("user", "email", "vault-user@test.local")
        config.set_value("init", "defaultBranch", "main")

    # Create initial commit on main
    initial_file = vault_path / "README.md"
    initial_file.write_text("# Test Vault\nInitial notes.\n", encoding="utf-8")
    repo.index.add(["README.md"])
    repo.index.commit("Initial vault commit")

    # Rename active branch to main if Git initialized with master
    if repo.active_branch.name != "main":
        repo.git.branch("-M", "main")

    repo.close()
    return vault_path


@pytest.fixture
def empty_mock_vault(tmp_path: Path) -> Path:
    """Create a temporary initialized Git repository with zero commits."""
    vault_path = tmp_path / "empty_vault"
    vault_path.mkdir(parents=True, exist_ok=True)
    repo = git.Repo.init(str(vault_path))
    repo.close()
    return vault_path


# --- Initialization & Repository Validation Tests ---


def test_vault_not_git_repository_raises_error(tmp_path: Path) -> None:
    """Verify that a directory without .git raises VaultNotGitRepositoryError."""
    non_git_dir = tmp_path / "plain_dir"
    non_git_dir.mkdir()

    with pytest.raises(VaultNotGitRepositoryError) as exc_info:
        GitWorktreeManager(non_git_dir)

    assert "not a valid git repository" in str(exc_info.value)
    assert ".git missing" in str(exc_info.value)


def test_vault_nonexistent_directory_raises_error(tmp_path: Path) -> None:
    """Verify that a non-existent vault path raises VaultNotGitRepositoryError."""
    missing_path = tmp_path / "does_not_exist"
    with pytest.raises(VaultNotGitRepositoryError) as exc_info:
        GitWorktreeManager(missing_path)

    assert "does not exist" in str(exc_info.value)


def test_vault_file_path_raises_error(tmp_path: Path) -> None:
    """Verify that pointing to a regular file instead of a directory raises an error."""
    file_path = tmp_path / "some_file.txt"
    file_path.write_text("content", encoding="utf-8")

    with pytest.raises(VaultNotGitRepositoryError) as exc_info:
        GitWorktreeManager(file_path)

    assert "not a directory" in str(exc_info.value)


def test_vault_allow_init(tmp_path: Path) -> None:
    """Verify that allow_init=True initializes git in the target directory."""
    target_dir = tmp_path / "auto_init_vault"
    target_dir.mkdir()

    with GitWorktreeManager(target_dir, allow_init=True) as mgr:
        assert (target_dir / ".git").exists()
        assert mgr.vault_path == target_dir
        assert mgr.has_commits() is False


def test_git_manager_alias(mock_vault: Path) -> None:
    """Verify GitManager is an alias for GitWorktreeManager."""
    with GitManager(mock_vault) as mgr:
        assert isinstance(mgr, GitWorktreeManager)


# --- .gitignore Management Tests ---


def test_ensure_gitignore_created(mock_vault: Path) -> None:
    """Verify .gitignore is created if missing and contains .synapse/."""
    gitignore = mock_vault / ".gitignore"
    if gitignore.exists():
        gitignore.unlink()

    with GitWorktreeManager(mock_vault) as mgr:
        mgr.ensure_gitignore()
        assert gitignore.exists()
        content = gitignore.read_text(encoding="utf-8")
        assert ".synapse/" in content


def test_ensure_gitignore_appended(mock_vault: Path) -> None:
    """Verify .synapse/ is appended to existing .gitignore without deleting existing entries."""
    gitignore = mock_vault / ".gitignore"
    gitignore.write_text("*.tmp\n.DS_Store\n", encoding="utf-8")

    with GitWorktreeManager(mock_vault) as mgr:
        mgr.ensure_gitignore()
        content = gitignore.read_text(encoding="utf-8")
        assert "*.tmp" in content
        assert ".DS_Store" in content
        assert ".synapse/" in content


def test_ensure_gitignore_idempotent(mock_vault: Path) -> None:
    """Verify .synapse/ is not duplicated if already present in .gitignore."""
    gitignore = mock_vault / ".gitignore"
    gitignore.write_text(".synapse/\n", encoding="utf-8")

    with GitWorktreeManager(mock_vault) as mgr:
        mgr.ensure_gitignore()
        content = gitignore.read_text(encoding="utf-8")
        assert content.count(".synapse/") == 1


# --- Worktree Provisioning & Lifecycle Tests ---


def test_ensure_worktree_provisions_linked_worktree(mock_vault: Path) -> None:
    """Verify that ensure_worktree creates `<vault>/.synapse/worktree` linked to primary repo."""
    with GitWorktreeManager(mock_vault) as mgr:
        wt_repo = mgr.ensure_worktree()
        worktree_path = mock_vault / ".synapse" / "worktree"

        assert worktree_path.exists()
        assert (worktree_path / ".git").is_file()  # Linked worktrees have .git file
        assert wt_repo.working_tree_dir == str(worktree_path)

        # Idempotent second call
        wt_repo2 = mgr.ensure_worktree()
        assert wt_repo2.working_tree_dir == str(worktree_path)


def test_ensure_worktree_custom_path(mock_vault: Path, tmp_path: Path) -> None:
    """Verify custom worktree path configuration."""
    custom_wt = tmp_path / "custom_worktree_location"
    with GitWorktreeManager(mock_vault, worktree_path=custom_wt) as mgr:
        wt_repo = mgr.ensure_worktree()
        assert custom_wt.exists()
        assert wt_repo.working_tree_dir == str(custom_wt)


def test_ensure_worktree_repairs_corrupted_directory(mock_vault: Path) -> None:
    """Verify that a corrupted worktree directory is cleaned up and re-provisioned."""
    with GitWorktreeManager(mock_vault) as mgr:
        # First ensure healthy worktree
        mgr.ensure_worktree()
        worktree_path = mgr.worktree_path

        # Simulate corruption by deleting .git file and placing junk
        git_link = worktree_path / ".git"
        if git_link.exists():
            git_link.unlink()
        (worktree_path / "corrupted_file.bin").write_bytes(b"corrupt")

        # Calling ensure_worktree should heal and restore valid worktree
        wt_repo = mgr.ensure_worktree(force_repair=True)
        assert (worktree_path / ".git").is_file()
        assert wt_repo.working_tree_dir == str(worktree_path)


# --- Branch Naming & Normalization Tests ---


@pytest.mark.parametrize(
    ("input_str", "expected"),
    [
        ("researcher", "researcher"),
        ("agent@claude/3.5", "agent-claude-3.5"),
        ("session 123", "session-123"),
        ("sess:test?*[]", "sess-test"),
        ("..hidden..", "hidden"),
        ("branch.lock", "branch"),
        ("   padded   ", "padded"),
        ("", "default"),
        ("---", "default"),
    ],
)
def test_normalize_branch_component(input_str: str, expected: str) -> None:
    """Verify that normalize_branch_component strips illegal Git branch characters."""
    assert normalize_branch_component(input_str) == expected


def test_format_session_branch_name(mock_vault: Path) -> None:
    """Verify session branch name formatting."""
    with GitWorktreeManager(mock_vault) as mgr:
        # Standard
        assert mgr.format_session_branch_name("claude", "sess-1") == "agent/claude/sess-1"
        # With agent/ prefix
        assert mgr.format_session_branch_name("agent/gemini", "run-2") == "agent/gemini/run-2"
        # With weird characters
        assert (
            mgr.format_session_branch_name("agent 007!", "sess:42/sub")
            == "agent/agent-007/sess-42-sub"
        )


# --- Branch Creation, Checkout & Isolation Tests ---


def test_get_or_create_session_branch(mock_vault: Path) -> None:
    """Verify session branch is created and checked out in the worktree."""
    with GitWorktreeManager(mock_vault) as mgr:
        branch = mgr.get_or_create_session_branch("writer", "session-alpha")
        assert branch == "agent/writer/session-alpha"
        assert mgr.get_current_worktree_branch() == branch

        # Re-calling returns the same branch idempotently
        branch_again = mgr.get_or_create_session_branch("writer", "session-alpha")
        assert branch_again == branch
        assert mgr.get_current_worktree_branch() == branch


def test_branch_isolation_leaves_primary_vault_untouched(mock_vault: Path) -> None:
    """
    CRITICAL: Verify that creating branches and committing inside worktree
    does NOT alter primary vault HEAD or working tree files.
    """
    with GitWorktreeManager(mock_vault) as mgr:
        # Record primary vault initial state
        primary_head_before = mgr.primary_repo.head.commit.hexsha
        primary_branch_before = mgr.primary_repo.active_branch.name

        # Create session branch in worktree
        branch_name = mgr.get_or_create_session_branch("isolator", "session-iso")
        assert branch_name == "agent/isolator/session-iso"

        # Create a new note inside the worktree directory
        note_rel_path = "notes/agent_thought.md"
        worktree_note = mgr.worktree_path / note_rel_path
        worktree_note.parent.mkdir(parents=True, exist_ok=True)
        worktree_note.write_text("# Agent Thought\nIsolated note content.\n", encoding="utf-8")

        # Stage and commit in worktree
        commit_sha = mgr.stage_and_commit(
            agent_id="isolator",
            session_id="session-iso",
            file_path=note_rel_path,
            message="Captured thought on graph architecture",
        )
        assert len(commit_sha) == 40

        # Assert primary vault HEAD and branch are 100% UNTOUCHED
        assert mgr.primary_repo.head.commit.hexsha == primary_head_before
        assert mgr.primary_repo.active_branch.name == primary_branch_before

        # Assert primary vault working directory has NO trace of the new file
        primary_vault_note = mock_vault / note_rel_path
        assert primary_vault_note.exists() is False


# --- Staging & Structured Commit Tests ---


def test_stage_and_commit_structured_format(mock_vault: Path) -> None:
    """Verify structured commit messages and authoring attributes."""
    with GitWorktreeManager(mock_vault) as mgr:
        agent_id = "researcher"
        session_id = "sess-structure"
        mgr.get_or_create_session_branch(agent_id, session_id)

        note_rel = "research.md"
        worktree_file = mgr.worktree_path / note_rel
        worktree_file.write_text("Research findings on LanceDB.\n", encoding="utf-8")

        commit_sha = mgr.stage_and_commit(
            agent_id=agent_id,
            session_id=session_id,
            file_path=note_rel,
            message="Foundations of vector indexing",
        )

        # Inspect commit details from the worktree repo
        wt_commit = mgr.worktree_repo.commit(commit_sha)
        assert wt_commit.author.name == agent_id
        assert wt_commit.author.email == f"{agent_id}@synapse.local"
        commit_msg = str(wt_commit.message)
        assert commit_msg.startswith(f"[capture] {agent_id} @ ")
        assert commit_msg.endswith(": Foundations of vector indexing")


def test_stage_and_commit_pre_structured_message(mock_vault: Path) -> None:
    """Verify that an already structured commit message is preserved."""
    with GitWorktreeManager(mock_vault) as mgr:
        agent_id = "editor"
        session_id = "sess-pre"
        mgr.get_or_create_session_branch(agent_id, session_id)

        worktree_file = mgr.worktree_path / "edit.md"
        worktree_file.write_text("Edited content.\n", encoding="utf-8")

        raw_msg = "[edit] editor @ 2026-10-02: Modified section header"
        commit_sha = mgr.stage_and_commit(
            agent_id=agent_id,
            session_id=session_id,
            file_path="edit.md",
            message=raw_msg,
        )

        wt_commit = mgr.worktree_repo.commit(commit_sha)
        assert str(wt_commit.message) == raw_msg


def test_stage_and_commit_custom_author_and_timestamp(mock_vault: Path) -> None:
    """Verify stage_and_commit accepts custom author details and timestamp."""
    with GitWorktreeManager(mock_vault) as mgr:
        mgr.get_or_create_session_branch("custom_agent", "sess-custom")

        worktree_file = mgr.worktree_path / "custom.md"
        worktree_file.write_text("Custom metadata test.\n", encoding="utf-8")

        custom_ts = "2026-10-02T12:00:00Z"
        commit_sha = mgr.stage_and_commit(
            agent_id="custom_agent",
            session_id="sess-custom",
            file_path="custom.md",
            message="Custom author test",
            timestamp=custom_ts,
            author_name="Custom Human Agent",
            author_email="human@custom.corp",
        )

        wt_commit = mgr.worktree_repo.commit(commit_sha)
        assert wt_commit.author.name == "Custom Human Agent"
        assert wt_commit.author.email == "human@custom.corp"
        assert f"custom_agent @ {custom_ts}:" in str(wt_commit.message)


def test_stage_and_commit_missing_file_raises_error(mock_vault: Path) -> None:
    """Verify attempting to stage non-existent file raises FileNotFoundError."""
    with GitWorktreeManager(mock_vault) as mgr:
        mgr.get_or_create_session_branch("tester", "sess-fail")

        with pytest.raises(FileNotFoundError) as exc_info:
            mgr.stage_and_commit("tester", "sess-fail", "non_existent.md", "Will fail")

        assert "does not exist in worktree" in str(exc_info.value)


def test_stage_and_commit_outside_path_raises_error(mock_vault: Path, tmp_path: Path) -> None:
    """Verify attempting to stage a path outside vault/worktree raises WorktreeError."""
    outside_file = tmp_path / "outside.md"
    outside_file.write_text("outside", encoding="utf-8")

    with GitWorktreeManager(mock_vault) as mgr:
        mgr.get_or_create_session_branch("tester", "sess-outside")

        with pytest.raises(WorktreeError) as exc_info:
            mgr.stage_and_commit("tester", "sess-outside", outside_file, "Will fail")

        assert "must be located within vault" in str(exc_info.value)


# --- Unified Diff Tests ---


def test_get_branch_diff_unified(mock_vault: Path) -> None:
    """Verify unified diff generation comparing session branch to main."""
    with GitWorktreeManager(mock_vault) as mgr:
        agent_id = "diff_tester"
        session_id = "sess-diff"
        branch_name = mgr.get_or_create_session_branch(agent_id, session_id)

        # Write and commit a new note in worktree
        new_file = mgr.worktree_path / "notes" / "algorithm.md"
        new_file.parent.mkdir(parents=True, exist_ok=True)
        new_file.write_text(
            "# RRF Algorithm\nReciprocal rank fusion implementation.\n", encoding="utf-8"
        )

        mgr.stage_and_commit(
            agent_id=agent_id,
            session_id=session_id,
            file_path="notes/algorithm.md",
            message="Add RRF algorithm notes",
        )

        diff = mgr.get_branch_diff(branch_name)
        assert "diff --git" in diff
        assert "notes/algorithm.md" in diff
        assert "+# RRF Algorithm" in diff
        assert "+Reciprocal rank fusion implementation." in diff


def test_get_branch_diff_specific_file(mock_vault: Path) -> None:
    """Verify get_branch_diff filtered to a specific file."""
    with GitWorktreeManager(mock_vault) as mgr:
        agent = "multi_diff"
        sess = "s1"
        branch = mgr.get_or_create_session_branch(agent, sess)

        file_a = mgr.worktree_path / "a.md"
        file_a.write_text("File A content\n", encoding="utf-8")
        mgr.stage_and_commit(agent, sess, "a.md", "Add A")

        file_b = mgr.worktree_path / "b.md"
        file_b.write_text("File B content\n", encoding="utf-8")
        mgr.stage_and_commit(agent, sess, "b.md", "Add B")

        # Diff only a.md
        diff_a = mgr.get_branch_diff(branch, file_path="a.md")
        assert "a.md" in diff_a
        assert "b.md" not in diff_a


def test_get_branch_diff_invalid_branches_raises_error(mock_vault: Path) -> None:
    """Verify get_branch_diff raises BranchNotFoundError for missing branches."""
    with GitWorktreeManager(mock_vault) as mgr:
        with pytest.raises(BranchNotFoundError) as exc_info:
            mgr.get_branch_diff("agent/nonexistent/branch")
        assert "Session branch 'agent/nonexistent/branch' not found" in str(exc_info.value)

        with pytest.raises(BranchNotFoundError) as exc_info:
            mgr.get_branch_diff("main", base_branch="nonexistent_base")
        assert "Base branch 'nonexistent_base' not found" in str(exc_info.value)


# --- Listing Session Branches ---


def test_list_session_branches(mock_vault: Path) -> None:
    """Verify list_session_branches enumerates agent branches with optional agent filtering."""
    with GitWorktreeManager(mock_vault) as mgr:
        mgr.get_or_create_session_branch("agent_a", "sess-1")
        mgr.get_or_create_session_branch("agent_a", "sess-2")
        mgr.get_or_create_session_branch("agent_b", "sess-1")

        all_branches = mgr.list_session_branches()
        assert "agent/agent_a/sess-1" in all_branches
        assert "agent/agent_a/sess-2" in all_branches
        assert "agent/agent_b/sess-1" in all_branches

        agent_a_branches = mgr.list_session_branches(agent_id="agent_a")
        assert len(agent_a_branches) == 2
        assert "agent/agent_a/sess-1" in agent_a_branches
        assert "agent/agent_b/sess-1" not in agent_a_branches


# --- Empty Repository Handling ---


def test_empty_repository_worktree_provisioning(empty_mock_vault: Path) -> None:
    """Verify GitWorktreeManager operates gracefully on a repository with 0 initial commits."""
    with GitWorktreeManager(empty_mock_vault) as mgr:
        assert mgr.has_commits() is False

        # ensure_worktree provisions orphan worktree
        wt_repo = mgr.ensure_worktree()
        assert wt_repo.working_tree_dir == str(empty_mock_vault / ".synapse" / "worktree")

        # Session branch can be created
        branch = mgr.get_or_create_session_branch("bootstrap", "init-session")
        assert branch == "agent/bootstrap/init-session"

        # Commit initial file in worktree
        init_file = mgr.worktree_path / "hello.md"
        init_file.write_text("# Hello World\n", encoding="utf-8")
        commit_sha = mgr.stage_and_commit(
            agent_id="bootstrap",
            session_id="init-session",
            file_path="hello.md",
            message="First commit in orphan branch",
        )
        assert len(commit_sha) == 40
        assert str(mgr.worktree_repo.commit(commit_sha).message).startswith(
            "[capture] bootstrap @ "
        )
