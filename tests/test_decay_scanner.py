"""
Unit and integration tests for the Synapse vault decay scanner (v0.6.1).
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import git
import pytest

from synapse.audit import (
    DecayScanner,
    format_decay_report,
    scan_decay,
)
from synapse.graph.builder import GraphBuilder
from synapse.models import MarkdownChunk
from synapse.storage.graph_store import SQLiteGraphStore
from synapse.storage.vector import LanceVectorStore
from synapse.write.git_manager import GitWorktreeManager


@pytest.fixture
def mock_vault(tmp_path: Path) -> Path:
    """Fixture providing a mock Obsidian vault path."""
    vault = tmp_path / "test_vault"
    vault.mkdir(parents=True, exist_ok=True)
    return vault


@pytest.fixture
def memory_graph_store() -> SQLiteGraphStore:
    """Fixture providing an in-memory SQLiteGraphStore."""
    store = SQLiteGraphStore(db_path=":memory:")
    return store


@pytest.fixture
def temp_vector_store(tmp_path: Path) -> LanceVectorStore:
    """Fixture providing an isolated temporary LanceDB vector store."""
    lance_dir = tmp_path / "lancedb"
    return LanceVectorStore(database_dir=lance_dir, dimension=8)


# ---------------------------------------------------------------------------
# Test 1: Stale Drafts Detection
# ---------------------------------------------------------------------------


def test_stale_drafts_detection(mock_vault: Path, memory_graph_store: SQLiteGraphStore) -> None:
    """Verify stale unreviewed draft notes are flagged based on modification time threshold."""
    ref_time = 1700000000.0  # Deterministic reference timestamp

    # 1. Stale draft: modified 20 days prior to ref_time
    mtime_stale = ref_time - (20 * 86400)
    memory_graph_store.sync_note_graph(
        note_path="Notes/StaleIdea.md",
        title="Stale Idea",
        mtime=mtime_stale,
        status="draft",
        tags=["brainstorm"],
    )

    # 2. Fresh draft: modified 3 days prior to ref_time
    mtime_fresh = ref_time - (3 * 86400)
    memory_graph_store.sync_note_graph(
        note_path="Notes/FreshIdea.md",
        title="Fresh Idea",
        mtime=mtime_fresh,
        status="draft",
        tags=["active"],
    )

    # 3. Old reviewed note: modified 40 days prior, but status is 'reviewed'
    mtime_reviewed = ref_time - (40 * 86400)
    memory_graph_store.sync_note_graph(
        note_path="Notes/SolidArchitecture.md",
        title="Solid Architecture",
        mtime=mtime_reviewed,
        status="reviewed",
        tags=["core"],
    )

    # 4. Old superseded note: modified 50 days prior, but status is 'superseded'
    mtime_superseded = ref_time - (50 * 86400)
    memory_graph_store.sync_note_graph(
        note_path="Notes/OldVersion.md",
        title="Old Version",
        mtime=mtime_superseded,
        status="superseded",
        tags=["legacy"],
    )

    scanner = DecayScanner(
        vault_path=mock_vault,
        graph_store=memory_graph_store,
    )

    # Default threshold: 14 days
    stale_items = scanner.scan_stale_drafts(max_age_days=14, now=ref_time)
    assert len(stale_items) == 1
    assert stale_items[0].path == "Notes/StaleIdea.md"
    assert stale_items[0].title == "Stale Idea"
    assert stale_items[0].age_days >= 20.0
    assert stale_items[0].tags == ["brainstorm"]

    # Lower threshold: 2 days (both stale and fresh drafts flagged)
    all_drafts = scanner.scan_stale_drafts(max_age_days=2, now=ref_time)
    assert len(all_drafts) == 2
    paths = {d.path for d in all_drafts}
    assert paths == {"Notes/StaleIdea.md", "Notes/FreshIdea.md"}

    # Higher threshold: 25 days (none flagged)
    none_drafts = scanner.scan_stale_drafts(max_age_days=25, now=ref_time)
    assert len(none_drafts) == 0


def test_stale_draft_fallback_to_disk_mtime(
    mock_vault: Path, memory_graph_store: SQLiteGraphStore
) -> None:
    """Verify fallback to file mtime on disk when SQLite mtime is missing or zero."""
    note_file = mock_vault / "FileDraft.md"
    note_file.write_text("# File Draft\nSome draft content.", encoding="utf-8")

    # Sync node with mtime=0.0
    memory_graph_store.sync_note_graph(
        note_path="FileDraft.md",
        title="File Draft",
        mtime=0.0,
        status="draft",
    )

    file_stat_mtime = note_file.stat().st_mtime
    now = file_stat_mtime + (18 * 86400)  # 18 days later

    scanner = DecayScanner(
        vault_path=mock_vault,
        graph_store=memory_graph_store,
    )
    stale_items = scanner.scan_stale_drafts(max_age_days=14, now=now)
    assert len(stale_items) == 1
    assert stale_items[0].path == "FileDraft.md"
    assert stale_items[0].age_days >= 17.9


# ---------------------------------------------------------------------------
# Test 2: Abandoned Branches Detection
# ---------------------------------------------------------------------------


def test_abandoned_branches_detection(mock_vault: Path) -> None:
    """Verify detection of unmerged agent branches older than threshold."""
    repo = git.Repo.init(str(mock_vault))
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test Committer")
        cfg.set_value("user", "email", "test@synapse.local")

    # Create initial commit on main
    init_file = mock_vault / "README.md"
    init_file.write_text("# Test Vault", encoding="utf-8")
    repo.index.add(["README.md"])
    base_commit = repo.index.commit("Initial vault commit")

    try:
        repo.git.branch("-M", "main")
    except Exception:
        pass

    now = time.time()
    ten_days_ago = now - (10 * 86400)
    two_days_ago = now - (2 * 86400)
    twelve_days_ago = now - (12 * 86400)

    # 1. Unmerged branch created 10 days ago (abandoned)
    b_abandoned = repo.create_head("agent/claude/sess-old", base_commit)
    repo.head.reference = b_abandoned
    repo.head.reset(index=True, working_tree=True)
    f1 = mock_vault / "note1.md"
    f1.write_text("Old note", encoding="utf-8")
    repo.index.add(["note1.md"])
    actor = git.Actor("claude", "claude@synapse.local")
    repo.index.commit(
        "Agent old capture",
        author=actor,
        committer=actor,
        author_date=datetime.fromtimestamp(ten_days_ago, tz=UTC).strftime(
            "%Y-%m-%d %H:%M:%S +0000"
        ),
        commit_date=datetime.fromtimestamp(ten_days_ago, tz=UTC).strftime(
            "%Y-%m-%d %H:%M:%S +0000"
        ),
    )

    # 2. Unmerged branch created 2 days ago (fresh)
    b_fresh = repo.create_head("agent/claude/sess-fresh", base_commit)
    repo.head.reference = b_fresh
    repo.head.reset(index=True, working_tree=True)
    f2 = mock_vault / "note2.md"
    f2.write_text("Fresh note", encoding="utf-8")
    repo.index.add(["note2.md"])
    repo.index.commit(
        "Agent fresh capture",
        author=actor,
        committer=actor,
        author_date=datetime.fromtimestamp(two_days_ago, tz=UTC).strftime(
            "%Y-%m-%d %H:%M:%S +0000"
        ),
        commit_date=datetime.fromtimestamp(two_days_ago, tz=UTC).strftime(
            "%Y-%m-%d %H:%M:%S +0000"
        ),
    )

    # 3. Branch created 12 days ago, but merged into main
    b_merged = repo.create_head("agent/codex/sess-merged", base_commit)
    repo.head.reference = b_merged
    repo.head.reset(index=True, working_tree=True)
    f3 = mock_vault / "note3.md"
    f3.write_text("Merged note", encoding="utf-8")
    repo.index.add(["note3.md"])
    actor_codex = git.Actor("codex", "codex@synapse.local")
    repo.index.commit(
        "Codex capture",
        author=actor_codex,
        committer=actor_codex,
        author_date=datetime.fromtimestamp(twelve_days_ago, tz=UTC).strftime(
            "%Y-%m-%d %H:%M:%S +0000"
        ),
        commit_date=datetime.fromtimestamp(twelve_days_ago, tz=UTC).strftime(
            "%Y-%m-%d %H:%M:%S +0000"
        ),
    )
    # Switch back to main and merge b_merged
    repo.heads.main.checkout()
    repo.git.merge("agent/codex/sess-merged")

    # 4. Non-agent branch created 20 days ago
    repo.create_head("feature/human-work", base_commit)

    git_mgr = GitWorktreeManager(vault_path=mock_vault)
    scanner = DecayScanner(vault_path=mock_vault, git_manager=git_mgr)

    abandoned = scanner.scan_abandoned_branches(branch_age_days=7, now=now)
    assert len(abandoned) == 1
    assert abandoned[0].branch == "agent/claude/sess-old"
    assert abandoned[0].agent_id == "claude"
    assert abandoned[0].session_id == "sess-old"
    assert abandoned[0].age_days >= 9.9
    assert abandoned[0].commit_message == "Agent old capture"
    assert "claude" in abandoned[0].author

    git_mgr.close()
    repo.close()


def test_abandoned_branches_non_git_vault(mock_vault: Path) -> None:
    """Verify non-git vault returns empty abandoned branches cleanly."""
    scanner = DecayScanner(vault_path=mock_vault)
    branches = scanner.scan_abandoned_branches()
    assert branches == []


# ---------------------------------------------------------------------------
# Test 3: Dangling Wikilinks Detection
# ---------------------------------------------------------------------------


def test_dangling_links_detection(mock_vault: Path, memory_graph_store: SQLiteGraphStore) -> None:
    """Verify broken wikilinks pointing to non-existent notes are detected."""
    builder = GraphBuilder(graph_store=memory_graph_store)

    # Note 1 exists and links to Note 2 (valid) and GhostNote (broken)
    content_note1 = (
        "# Note 1\n\n"
        "Here is a valid link to [[Note2]] and a broken link to [[GhostNote]].\n"
        "Also a link to an anchored section [[MissingDoc#Section|Alias]].\n"
    )
    # Note 2 exists and has no broken links
    content_note2 = "# Note 2\n\nAll clear."

    builder.build_note("Note1.md", content_note1)
    builder.build_note("Note2.md", content_note2)

    scanner = DecayScanner(vault_path=mock_vault, graph_store=memory_graph_store)
    dangling = scanner.scan_dangling_links()

    assert len(dangling) == 2
    targets = {dl.target for dl in dangling}
    assert "GhostNote.md" in targets or "GhostNote" in targets
    assert "MissingDoc.md" in targets or "MissingDoc" in targets

    for dl in dangling:
        assert dl.source_path == "Note1.md"
        assert dl.context_snippet is not None


def test_dangling_links_recognizes_filesystem_files(
    mock_vault: Path, memory_graph_store: SQLiteGraphStore
) -> None:
    """Verify files on disk (e.g. attachments or unindexed files) are not flagged as broken."""
    # Create an attachment file directly in the vault
    pdf_file = mock_vault / "document.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 test")

    builder = GraphBuilder(graph_store=memory_graph_store)
    content = "# Note With Attachment\n\nReference to [[document.pdf]]."
    builder.build_note("NoteWithAttachment.md", content)

    scanner = DecayScanner(vault_path=mock_vault, graph_store=memory_graph_store)
    dangling = scanner.scan_dangling_links()
    assert dangling == []


# ---------------------------------------------------------------------------
# Test 4: Orphan Notes Detection
# ---------------------------------------------------------------------------


def test_orphan_notes_detection(mock_vault: Path, memory_graph_store: SQLiteGraphStore) -> None:
    """Verify detection of isolated notes having 0 incoming and 0 outgoing links."""
    builder = GraphBuilder(graph_store=memory_graph_store)

    # Connected cluster: Alpha <-> Beta
    builder.build_note("Alpha.md", "# Alpha\n\nLink to [[Beta]].")
    builder.build_note("Beta.md", "# Beta\n\nLink to [[Alpha]].")

    # Gamma has an incoming link from Alpha
    builder.build_note("Alpha_ext.md", "# Alpha Ext\n\nLink to [[Gamma]].")
    builder.build_note("Gamma.md", "# Gamma\n\nNo outgoing links, but has incoming link.")

    # Delta links to Alpha (outgoing link only)
    builder.build_note("Delta.md", "# Delta\n\nOutgoing link to [[Alpha]].")

    # Orphan 1: Truly isolated note
    builder.build_note("OrphanOne.md", "# Orphan One\n\nCompletely isolated text.")

    # Orphan 2: Has only tags, but no wikilinks
    builder.build_note(
        "TaggedOrphan.md",
        "---\ntags:\n  - isolated\n  - tagonly\n---\n# Tagged Orphan\nJust tags.",
    )

    # Orphan 3: Links only to itself
    builder.build_note(
        "SelfReferential.md", "# Self Referential\n\nOnly links to [[SelfReferential]]."
    )

    scanner = DecayScanner(vault_path=mock_vault, graph_store=memory_graph_store)
    orphans = scanner.scan_orphan_notes()

    orphan_paths = [o.path for o in orphans]
    assert "OrphanOne.md" in orphan_paths
    assert "TaggedOrphan.md" in orphan_paths
    assert "SelfReferential.md" in orphan_paths

    assert "Alpha.md" not in orphan_paths
    assert "Beta.md" not in orphan_paths
    assert "Gamma.md" not in orphan_paths
    assert "Delta.md" not in orphan_paths


# ---------------------------------------------------------------------------
# Test 5: Contradiction Candidates Detection
# ---------------------------------------------------------------------------


def test_contradiction_candidates_detection(
    mock_vault: Path,
    memory_graph_store: SQLiteGraphStore,
    temp_vector_store: LanceVectorStore,
) -> None:
    """
    Verify semantic vector similarity flags potential contradictory notes
    without explicit supersedes links.
    """
    builder = GraphBuilder(graph_store=memory_graph_store)

    # Note A: Python 3.10 is required
    builder.build_note(
        "Specs/PythonRequirement.md",
        (
            "---\ntags:\n  - python\n  - active\n---\n"
            "# Python Requirement\nPython 3.10 is strictly required."
        ),
    )
    # Note B: Python 3.12 is required (similar vector, differing claims/tags, no supersedes)
    builder.build_note(
        "Specs/Python312Requirement.md",
        (
            "---\ntags:\n  - python\n  - deprecated\n---\n"
            "# Python 3.12 Requirement\nPython 3.10 is not supported, 3.12 is required."
        ),
    )

    # Note C: Superset of note A with explicit 'supersedes' link
    builder.build_note(
        "Specs/PythonOfficial.md",
        (
            "---\nsupersedes: Specs/PythonRequirement.md\ntags:\n  - python\n---\n"
            "# Python Official\nPython 3.12 is required."
        ),
    )

    # Note D: Completely unrelated note (low similarity)
    builder.build_note("Recipes/Pancakes.md", "# Pancakes\nFlour, milk, eggs, sugar.")

    # Populate vector store with 8-dimensional test vectors
    vec_base = [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]
    # Highly similar to vec_base (cosine similarity > 0.95)
    vec_similar = [0.51, 0.49, 0.50, 0.50, 0.01, 0.0, 0.0, 0.0]
    # Orthogonal / unrelated
    vec_unrelated = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5]

    chunk_a = MarkdownChunk(
        id="chunk_a",
        note_path="Specs/PythonRequirement.md",
        chunk_index=0,
        content="Python 3.10 is strictly required.",
        metadata={"tags": ["python", "active"]},
        embedding=vec_base,
    )
    chunk_b = MarkdownChunk(
        id="chunk_b",
        note_path="Specs/Python312Requirement.md",
        chunk_index=0,
        content="Python 3.10 is not supported, 3.12 is required.",
        metadata={"tags": ["python", "deprecated"]},
        embedding=vec_similar,
    )
    chunk_c = MarkdownChunk(
        id="chunk_c",
        note_path="Specs/PythonOfficial.md",
        chunk_index=0,
        content="Python 3.12 is required.",
        metadata={"tags": ["python"]},
        embedding=vec_similar,
    )
    chunk_d = MarkdownChunk(
        id="chunk_d",
        note_path="Recipes/Pancakes.md",
        chunk_index=0,
        content="Flour, milk, eggs, sugar.",
        metadata={"tags": ["cooking"]},
        embedding=vec_unrelated,
    )

    temp_vector_store.upsert_note_chunks("Specs/PythonRequirement.md", [chunk_a])
    temp_vector_store.upsert_note_chunks("Specs/Python312Requirement.md", [chunk_b])
    temp_vector_store.upsert_note_chunks("Specs/PythonOfficial.md", [chunk_c])
    temp_vector_store.upsert_note_chunks("Recipes/Pancakes.md", [chunk_d])

    scanner = DecayScanner(
        vault_path=mock_vault,
        graph_store=memory_graph_store,
        vector_store=temp_vector_store,
    )

    candidates = scanner.scan_contradiction_candidates(similarity_threshold=0.88)

    # Specs/PythonRequirement.md and Specs/Python312Requirement.md should be flagged!
    pairs = {(c.note_a, c.note_b) for c in candidates}
    assert ("Specs/Python312Requirement.md", "Specs/PythonRequirement.md") in pairs or (
        "Specs/PythonRequirement.md",
        "Specs/Python312Requirement.md",
    ) in pairs

    # Specs/PythonOfficial.md supersedes Specs/PythonRequirement.md,
    # so it must NOT be flagged against it!
    assert ("Specs/PythonOfficial.md", "Specs/PythonRequirement.md") not in pairs
    assert ("Specs/PythonRequirement.md", "Specs/PythonOfficial.md") not in pairs

    # Pancakes is unrelated, so never flagged
    for pair in pairs:
        assert "Recipes/Pancakes.md" not in pair

    # Check candidate fields
    target_c = next(
        c
        for c in candidates
        if "PythonRequirement.md" in c.note_a or "PythonRequirement.md" in c.note_b
    )
    assert target_c.similarity > 0.88
    assert target_c.different_tags is True
    assert "differing tags" in target_c.reason.lower()


# ---------------------------------------------------------------------------
# Test 6: Full Operational Report & Markdown Formatting
# ---------------------------------------------------------------------------


def test_full_decay_scan_and_format_report(
    mock_vault: Path,
    memory_graph_store: SQLiteGraphStore,
    temp_vector_store: LanceVectorStore,
) -> None:
    """Verify scan_decay produces a complete structured dictionary and formatted summary."""
    now = 1700000000.0

    # 1. Stale draft
    memory_graph_store.sync_note_graph(
        note_path="Drafts/ProjectPlan.md",
        title="Project Plan",
        mtime=now - (25 * 86400),
        status="draft",
        tags=["planning"],
        links=[("Notes/Guide.md", "see [[Notes/Guide]]", "wikilink", 1.0)],
    )

    # 2. Dangling link: Note linking to missing TargetNote
    memory_graph_store.sync_note_graph(
        note_path="Notes/Guide.md",
        title="Guide",
        mtime=now - 86400,
        status="reviewed",
        links=[("TargetNote.md", "check [[TargetNote]]", "wikilink", 1.0)],
    )

    # 3. Orphan note
    memory_graph_store.sync_note_graph(
        note_path="Notes/Lonely.md",
        title="Lonely Note",
        mtime=now - (2 * 86400),
        status="reviewed",
    )

    # Execute full scan_decay
    report = scan_decay(
        vault_path=mock_vault,
        max_draft_age_days=14,
        branch_age_days=7,
        graph_store=memory_graph_store,
        vector_store=temp_vector_store,
        as_of=now,
    )

    assert "stale_drafts" in report
    assert "abandoned_branches" in report
    assert "dangling_links" in report
    assert "orphan_notes" in report
    assert "contradiction_candidates" in report
    assert "summary" in report

    assert report["summary"]["total_stale_drafts"] == 1
    assert report["summary"]["total_dangling_links"] == 1
    assert report["summary"]["total_orphan_notes"] == 1
    assert report["summary"]["total_abandoned_branches"] == 0

    assert report["stale_drafts"][0]["path"] == "Drafts/ProjectPlan.md"
    assert report["dangling_links"][0]["target"] == "TargetNote.md"
    assert report["orphan_notes"][0]["path"] == "Notes/Lonely.md"

    # Verify Markdown formatting
    formatted_md = format_decay_report(report)
    assert "# Synapse Vault Decay Audit Report" in formatted_md
    assert "## 1. Stale Unreviewed Drafts (1)" in formatted_md
    assert "ProjectPlan.md" in formatted_md
    assert "## 3. Dangling Wikilinks (1)" in formatted_md
    assert "TargetNote" in formatted_md
    assert "## 4. Orphan Notes (1)" in formatted_md
    assert "Lonely.md" in formatted_md


def test_decay_scanner_as_of_datetime(
    mock_vault: Path, memory_graph_store: SQLiteGraphStore
) -> None:
    """Verify passing a timezone-aware datetime to as_of works seamlessly."""
    dt = datetime(2026, 10, 15, 12, 0, 0, tzinfo=UTC)
    mtime = (dt - timedelta(days=20)).timestamp()

    memory_graph_store.sync_note_graph(
        note_path="Notes/DraftA.md",
        title="Draft A",
        mtime=mtime,
        status="draft",
    )

    report = scan_decay(
        vault_path=mock_vault,
        graph_store=memory_graph_store,
        as_of=dt,
        max_draft_age_days=14,
    )
    assert len(report["stale_drafts"]) == 1
    assert report["stale_drafts"][0]["path"] == "Notes/DraftA.md"
