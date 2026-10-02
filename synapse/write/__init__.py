"""
Write and staging pipeline for Synapse.

Provides isolated Git worktree management, branch-per-session lifecycles,
dual-mode patch application, and structured note authoring.
"""

from synapse.write.git_manager import (
    BranchNotFoundError,
    GitManager,
    GitManagerError,
    GitWorktreeManager,
    InvalidBranchNameError,
    VaultNotGitRepositoryError,
    WorktreeError,
    normalize_branch_component,
)

__all__ = [
    "GitManager",
    "GitWorktreeManager",
    "GitManagerError",
    "VaultNotGitRepositoryError",
    "WorktreeError",
    "BranchNotFoundError",
    "InvalidBranchNameError",
    "normalize_branch_component",
]
