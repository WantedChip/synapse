"""
Write and staging pipeline for Synapse.

Provides isolated Git worktree management, branch-per-session lifecycles,
dual-mode patch application, and structured note authoring with provenance frontmatter.
"""

from synapse.write.frontmatter_engine import (
    SYNAPSE_PROVENANCE_KEYS,
    format_agent_note,
    merge_existing_frontmatter,
)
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
from synapse.write.patcher import (
    AmbiguousMatchError,
    DiffHunk,
    PatchApplicationError,
    PatchError,
    PatchFormatError,
    TargetNotFoundError,
    apply_patch,
    apply_search_replace,
    apply_unified_diff,
    generate_unified_diff,
    parse_search_replace_blocks,
    parse_unified_diff,
)
from synapse.write.schema import (
    AgentNoteFrontmatter,
    default_created_timestamp,
    generate_note_id,
    slugify,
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
    "AgentNoteFrontmatter",
    "default_created_timestamp",
    "generate_note_id",
    "slugify",
    "SYNAPSE_PROVENANCE_KEYS",
    "format_agent_note",
    "merge_existing_frontmatter",
    "PatchError",
    "PatchFormatError",
    "PatchApplicationError",
    "AmbiguousMatchError",
    "TargetNotFoundError",
    "DiffHunk",
    "apply_patch",
    "apply_unified_diff",
    "apply_search_replace",
    "generate_unified_diff",
    "parse_unified_diff",
    "parse_search_replace_blocks",
]
