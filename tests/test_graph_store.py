"""Unit tests for SQLite graph storage, wikilink parsing, link resolution, and graph traversal."""

import sqlite3
from pathlib import Path

import pytest

from synapse.graph.builder import (
    GraphBuilder,
    WikilinkResolver,
    extract_context_snippet,
    extract_title_from_markdown,
    mask_code_spans,
    parse_inline_tags,
    parse_tags,
    parse_wikilinks,
    resolve_wikilink,
)
from synapse.models import GraphEdge
from synapse.storage.graph_store import SQLiteGraphStore

# ==============================================================================
# 1. SQLiteGraphStore Initialization and Lifecycle Tests
# ==============================================================================


def test_graph_store_in_memory_initialization() -> None:
    """Verify SQLiteGraphStore initializes cleanly with in-memory database."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        assert store.count_nodes() == 0
        assert store.count_edges() == 0

        # Verify tables exist
        cursor = store.conn.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = {row["name"] for row in cursor.fetchall()}
        assert "nodes" in tables
        assert "edges" in tables

        # Verify indices exist
        cursor = store.conn.execute("SELECT name FROM sqlite_master WHERE type='index';")
        indices = {row["name"] for row in cursor.fetchall()}
        assert "idx_edges_source" in indices
        assert "idx_edges_target" in indices
        assert "idx_edges_type" in indices
        assert "idx_nodes_status" in indices
    finally:
        store.close()


def test_graph_store_disk_initialization(tmp_path: Path) -> None:
    """Verify SQLiteGraphStore initializes on disk with directory auto-creation."""
    db_file = tmp_path / "custom_dir" / "graph.db"
    store = SQLiteGraphStore(db_path=db_file)
    try:
        assert db_file.exists()
        assert store.count_nodes() == 0
    finally:
        store.close()


def test_graph_store_database_dir_initialization(tmp_path: Path) -> None:
    """Verify SQLiteGraphStore initializes when database_dir is supplied."""
    store = SQLiteGraphStore(database_dir=str(tmp_path))
    try:
        expected_path = tmp_path / "graph.db"
        assert expected_path.exists()
    finally:
        store.close()


def test_graph_store_context_manager(tmp_path: Path) -> None:
    """Verify SQLiteGraphStore functions as a context manager and closes properly."""
    db_file = tmp_path / "cm_test.db"
    with SQLiteGraphStore(db_path=db_file) as store:
        store.sync_note_graph(note_path="Note.md", title="Note")
        assert store.count_nodes() == 1

    # Connection should be closed
    with pytest.raises(sqlite3.ProgrammingError):
        store.conn.execute("SELECT 1;")


# ==============================================================================
# 2. Atomic Synchronization and Edge Replacement Tests
# ==============================================================================


def test_sync_note_graph_basic() -> None:
    """Verify sync_note_graph records node metadata and outgoing edges."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        store.sync_note_graph(
            note_path="Projects/Alpha.md",
            title="Project Alpha",
            mtime=1700000000.0,
            status="reviewed",
            frontmatter={"confidence": "high", "author": "Alice"},
            links=[
                GraphEdge(
                    source_id="Projects/Alpha.md",
                    target_id="Concepts/Beta.md",
                    type="wikilink",
                    weight=1.0,
                    context_snippet="See Beta for details.",
                ),
                {"target_id": "Concepts/Gamma.md", "type": "wikilink", "weight": 0.8},
            ],
            tags=["architecture", "obsidian"],
        )

        assert store.count_nodes() == 1
        assert store.count_edges() == 4  # 2 wikilinks + 2 tags

        node = store.get_node("Projects/Alpha.md")
        assert node is not None
        assert node.id == "Projects/Alpha.md"
        assert node.title == "Project Alpha"
        assert node.mtime == 1700000000.0
        assert node.status == "reviewed"
        assert node.frontmatter["author"] == "Alice"
        assert "architecture" in node.tags
        assert "obsidian" in node.tags

        # Check outgoing links
        links = store.get_outgoing_links("Projects/Alpha.md", edge_type="wikilink")
        assert len(links) == 2
        targets = {link.target_id for link in links}
        assert targets == {"Concepts/Beta.md", "Concepts/Gamma.md"}

        # Check context snippet
        beta_edge = next(edge for edge in links if edge.target_id == "Concepts/Beta.md")
        assert beta_edge.context_snippet == "See Beta for details."
    finally:
        store.close()


def test_sync_note_graph_purges_prior_edges() -> None:
    """Verify updating a note cleanly purges prior edges and populates current edges."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        # Initial sync with links to B and C
        store.sync_note_graph(
            note_path="NoteA.md",
            title="Note A",
            links=[
                {"target_id": "NoteB.md", "type": "wikilink"},
                {"target_id": "NoteC.md", "type": "wikilink"},
            ],
            tags=["v1"],
        )
        assert store.count_edges() == 3

        # Backlinks to NoteC exist
        assert len(store.get_incoming_backlinks("NoteC.md")) == 1

        # Update NoteA: links to NoteB and NoteD (NoteC removed, v1 tag removed)
        store.sync_note_graph(
            note_path="NoteA.md",
            title="Note A Updated",
            status="reviewed",
            links=[
                {"target_id": "NoteB.md", "type": "wikilink"},
                {"target_id": "NoteD.md", "type": "wikilink"},
            ],
            tags=["v2", "updated"],
        )

        assert store.count_nodes() == 1
        assert store.count_edges() == 4  # 2 wikilinks + 2 tags

        # NoteC should NO LONGER have incoming backlink from NoteA
        assert len(store.get_incoming_backlinks("NoteC.md")) == 0

        # NoteD should now have incoming backlink
        backlinks_d = store.get_incoming_backlinks("NoteD.md")
        assert len(backlinks_d) == 1
        assert backlinks_d[0].source_id == "NoteA.md"

        # Outgoing links from NoteA are NoteB and NoteD
        outgoing = store.get_outgoing_links("NoteA.md", edge_type="wikilink")
        assert {o.target_id for o in outgoing} == {"NoteB.md", "NoteD.md"}
    finally:
        store.close()


def test_remove_note_graph() -> None:
    """Verify remove_note_graph removes the node and both outgoing and incoming edges."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        store.sync_note_graph(
            note_path="Source.md",
            title="Source",
            links=[{"target_id": "Target.md", "type": "wikilink"}],
        )
        store.sync_note_graph(
            note_path="Target.md",
            title="Target",
            links=[{"target_id": "Other.md", "type": "wikilink"}],
        )

        assert store.count_nodes() == 2
        assert store.count_edges() == 2

        # Remove Target.md: should delete Target.md node, incoming edge from Source.md,
        # and outgoing edge to Other.md
        store.remove_note_graph("Target.md")

        assert store.count_nodes() == 1
        assert store.get_node("Target.md") is None
        assert store.get_node("Source.md") is not None

        # Edges should be 0 because the only remaining node (Source) has its target (Target) removed
        assert store.count_edges() == 0
    finally:
        store.close()


# ==============================================================================
# 3. Query Methods, Filtering, and Traversal Tests
# ==============================================================================


def test_list_nodes_and_filtering() -> None:
    """Verify list_nodes with status filtering and limit."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        store.sync_note_graph("Draft1.md", status="draft")
        store.sync_note_graph("Draft2.md", status="draft")
        store.sync_note_graph("Reviewed1.md", status="reviewed")
        store.sync_note_graph("Superseded1.md", status="superseded")

        assert store.count_nodes() == 4

        drafts = store.list_nodes(status="draft")
        assert len(drafts) == 2
        assert {d.id for d in drafts} == {"Draft1.md", "Draft2.md"}

        reviewed = store.list_nodes(status="reviewed")
        assert len(reviewed) == 1
        assert reviewed[0].id == "Reviewed1.md"

        limited = store.list_nodes(limit=2)
        assert len(limited) == 2
    finally:
        store.close()


def test_get_adjacent_nodes_depth_1_and_2() -> None:
    """Verify get_adjacent_nodes returns neighbor nodes across 1 and 2 hops."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        # A -> B -> C -> D
        store.sync_note_graph("A.md", links=[("B.md", None)])
        store.sync_note_graph("B.md", links=[("C.md", None)])
        store.sync_note_graph("C.md", links=[("D.md", None)])
        store.sync_note_graph("D.md", links=[])

        # Depth 1 from B: outgoing is C, incoming is A
        adj_1_both = store.get_adjacent_nodes("B.md", depth=1, direction="both")
        assert {n.id for n in adj_1_both} == {"A.md", "C.md"}

        adj_1_out = store.get_adjacent_nodes("B.md", depth=1, direction="outgoing")
        assert {n.id for n in adj_1_out} == {"C.md"}

        adj_1_in = store.get_adjacent_nodes("B.md", depth=1, direction="incoming")
        assert {n.id for n in adj_1_in} == {"A.md"}

        # Depth 2 from A: reaches B and C
        adj_2_from_a = store.get_adjacent_nodes("A.md", depth=2, direction="outgoing")
        assert {n.id for n in adj_2_from_a} == {"B.md", "C.md"}

        # Depth 3 from A: reaches B, C, D
        adj_3_from_a = store.get_adjacent_nodes("A.md", depth=3, direction="outgoing")
        assert {n.id for n in adj_3_from_a} == {"B.md", "C.md", "D.md"}

        # Depth 0 returns empty
        assert store.get_adjacent_nodes("A.md", depth=0) == []
    finally:
        store.close()


def test_get_adjacent_nodes_with_cycles() -> None:
    """Verify get_adjacent_nodes avoids infinite loops in circular graphs."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        # A <-> B cycle
        store.sync_note_graph("A.md", links=[("B.md", None)])
        store.sync_note_graph("B.md", links=[("A.md", None)])

        adj = store.get_adjacent_nodes("A.md", depth=5)
        assert len(adj) == 1
        assert adj[0].id == "B.md"
    finally:
        store.close()


def test_get_adjacent_nodes_unresolved() -> None:
    """Verify include_unresolved returns stub GraphNodes for unindexed targets."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        # A links to Unwritten.md
        store.sync_note_graph("A.md", links=[("Unwritten.md", None)])

        # Without include_unresolved: returns empty since Unwritten is not in nodes
        adj_resolved_only = store.get_adjacent_nodes("A.md", depth=1, include_unresolved=False)
        assert len(adj_resolved_only) == 0

        # With include_unresolved: returns stub node
        adj_with_unresolved = store.get_adjacent_nodes("A.md", depth=1, include_unresolved=True)
        assert len(adj_with_unresolved) == 1
        stub = adj_with_unresolved[0]
        assert stub.id == "Unwritten.md"
        assert stub.title == "Unwritten"
        assert stub.node_type == "unresolved"
    finally:
        store.close()


def test_get_unresolved_links() -> None:
    """Verify get_unresolved_links identifies wikilink targets missing from nodes table."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        store.sync_note_graph("A.md", links=[("B.md", None), ("Missing.md", None)])
        store.sync_note_graph("B.md", links=[("Missing.md", None), ("AnotherMissing.md", None)])

        unresolved = store.get_unresolved_links()
        assert set(unresolved) == {"Missing.md", "AnotherMissing.md"}
    finally:
        store.close()


def test_tags_queries() -> None:
    """Verify tag querying methods get_notes_for_tag and get_all_tags."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        store.sync_note_graph("Note1.md", tags=["science", "python"])
        store.sync_note_graph("Note2.md", tags=["python", "ai"])
        store.sync_note_graph("Note3.md", tags=["history"])

        all_tags = store.get_all_tags()
        assert set(all_tags) == {"science", "python", "ai", "history"}

        # Query by tag string with or without #
        python_notes = store.get_notes_for_tag("python")
        assert {n.id for n in python_notes} == {"Note1.md", "Note2.md"}

        python_hash_notes = store.get_notes_for_tag("#python")
        assert {n.id for n in python_hash_notes} == {"Note1.md", "Note2.md"}

        science_notes = store.get_notes_for_tag("science")
        assert {n.id for n in science_notes} == {"Note1.md"}
    finally:
        store.close()


def test_clear_store() -> None:
    """Verify clear purges all data."""
    store = SQLiteGraphStore(db_path=":memory:")
    try:
        store.sync_note_graph("A.md", links=[("B.md", None)], tags=["test"])
        assert store.count_nodes() == 1
        assert store.count_edges() == 2

        store.clear()
        assert store.count_nodes() == 0
        assert store.count_edges() == 0
    finally:
        store.close()


# ==============================================================================
# 4. Code Spans Masking Tests
# ==============================================================================


def test_mask_code_spans_fences_and_inline() -> None:
    """Verify mask_code_spans masks both code fences and inline backticks."""
    text = (
        "Before link [[Real1]].\n"
        "```python\n"
        "# [[Hidden In Code]] and #fake_tag\n"
        "```\n"
        "Middle link [[Real2]] and `inline [[Hidden Inline]] and #fake2`.\n"
        "~~~markdown\n"
        "[[Hidden Tilde]]\n"
        "~~~\n"
        "After link [[Real3]]."
    )
    masked = mask_code_spans(text)
    assert len(masked) == len(text)
    assert masked.count("\n") == text.count("\n")

    # Hidden links should not appear in masked text
    assert "[[Hidden In Code]]" not in masked
    assert "[[Hidden Inline]]" not in masked
    assert "[[Hidden Tilde]]" not in masked
    assert "#fake_tag" not in masked
    assert "#fake2" not in masked

    # Real links should remain intact
    assert "[[Real1]]" in masked
    assert "[[Real2]]" in masked
    assert "[[Real3]]" in masked


# ==============================================================================
# 5. Wikilink Parsing Tests
# ==============================================================================


def test_parse_wikilinks_standard_and_piped() -> None:
    """Verify wikilink parser correctly extracts standard, piped, and anchored wikilinks."""
    text = (
        "Here is [[Simple Note]] and a piped [[Target Note|Custom Alias]].\n"
        "Also a section link [[Section Note#Architecture]] and anchored alias "
        "[[Full Note#Header|Display Text]]."
    )
    links = parse_wikilinks(text)
    assert len(links) == 4

    assert links[0].target == "Simple Note"
    assert links[0].alias is None
    assert links[0].anchor is None

    assert links[1].target == "Target Note"
    assert links[1].alias == "Custom Alias"
    assert links[1].anchor is None

    assert links[2].target == "Section Note"
    assert links[2].alias is None
    assert links[2].anchor == "Architecture"

    assert links[3].target == "Full Note"
    assert links[3].alias == "Display Text"
    assert links[3].anchor == "Header"


def test_parse_wikilinks_ignores_code_blocks() -> None:
    """Verify wikilinks inside code fences or backticks are ignored."""
    text = (
        "Visible [[Link One]].\n"
        "```python\n"
        "link = '[[Link In Fence]]'\n"
        "```\n"
        "Another visible [[Link Two]] with `code [[Link In Inline]]`."
    )
    links = parse_wikilinks(text)
    assert len(links) == 2
    assert [link.target for link in links] == ["Link One", "Link Two"]


def test_parse_wikilinks_no_false_positives_for_brackets() -> None:
    """Verify single brackets and triple brackets are not treated as wikilinks."""
    text = "Check [Markdown Link](https://example.com) and [[[Triple Bracket]]] and empty [[]]."
    links = parse_wikilinks(text)
    assert len(links) == 0


def test_parse_wikilinks_embeds() -> None:
    """Verify ![[Embed]] is parsed with is_embed=True."""
    text = "Here is an image ![[diagram.png]] and a note embed ![[Subnote#Section]]."
    links = parse_wikilinks(text)
    assert len(links) == 2
    assert links[0].is_embed is True
    assert links[0].target == "diagram.png"
    assert links[1].is_embed is True
    assert links[1].target == "Subnote"


def test_extract_context_snippet() -> None:
    """Verify context snippet extraction cleans lists and bounds long lines."""
    text = "- Review [[Project Plan]] before tomorrow morning's roadmap discussion."
    snippet = extract_context_snippet(
        text, text.index("[[Project Plan]]"), text.index("[[Project Plan]]") + 16
    )
    assert snippet == "Review [[Project Plan]] before tomorrow morning's roadmap discussion."


# ==============================================================================
# 6. Tag Parsing Tests
# ==============================================================================


def test_parse_inline_tags() -> None:
    """Verify inline tag parser matches tags and ignores false positives."""
    text = (
        "# Heading 1\n"
        "## Heading 2\n"
        "Tags here: #project, #nested/sub/tag, #tag-with-dash, #tag_123.\n"
        "In parens: (#parenthesis_tag)\n"
        "Mid-word not a tag: email@foo#bar\n"
        "Pure number not a tag: #1234\n"
        "```\n"
        "#code_tag\n"
        "```\n"
        "End of note."
    )
    tags = parse_inline_tags(text)
    tag_names = [t.tag for t in tags]

    assert "project" in tag_names
    assert "nested/sub/tag" in tag_names
    assert "tag-with-dash" in tag_names
    assert "tag_123" in tag_names
    assert "parenthesis_tag" in tag_names

    # Check exclusions
    assert "Heading" not in tag_names
    assert "1234" not in tag_names
    assert "code_tag" not in tag_names


def test_parse_tags_merging() -> None:
    """Verify parse_tags merges inline tags and frontmatter tags with deduplication."""
    text = "Body with #inline and #SHARED tag."
    frontmatter_tags = ["shared", "frontmatter_only"]

    merged = parse_tags(text, frontmatter_tags=frontmatter_tags)
    assert set(merged) == {"inline", "SHARED", "frontmatter_only"}


# ==============================================================================
# 7. Wikilink Target Resolution Tests
# ==============================================================================


def test_wikilink_resolver_exact_and_extensions() -> None:
    """Verify WikilinkResolver resolves exact paths with or without .md extension."""
    vault = ["Notes/Idea.md", "Projects/Alpha.md", "README.md"]
    resolver = WikilinkResolver(vault_files=vault)

    # With .md
    path, resolved = resolver.resolve("Projects/Alpha.md")
    assert resolved is True
    assert path == "Projects/Alpha.md"

    # Without .md
    path, resolved = resolver.resolve("Projects/Alpha")
    assert resolved is True
    assert path == "Projects/Alpha.md"


def test_wikilink_resolver_basename_across_vault() -> None:
    """Verify WikilinkResolver finds notes anywhere in the vault by basename."""
    vault = ["Subfolder/Nested/Deep Note.md", "Other/Target.md"]
    resolver = WikilinkResolver(vault_files=vault)

    path, resolved = resolver.resolve("Deep Note")
    assert resolved is True
    assert path == "Subfolder/Nested/Deep Note.md"


def test_wikilink_resolver_relative_to_source_folder() -> None:
    """Verify WikilinkResolver prioritizes the source note's folder for collisions."""
    vault = ["Docs/Common.md", "Projects/Common.md"]
    resolver = WikilinkResolver(vault_files=vault)

    # When source is in Projects, resolve Common to Projects/Common.md
    path, resolved = resolver.resolve("Common", source_path="Projects/Alpha.md")
    assert resolved is True
    assert path == "Projects/Common.md"

    # When source is in Docs, resolve Common to Docs/Common.md
    path, resolved = resolver.resolve("Common", source_path="Docs/Index.md")
    assert resolved is True
    assert path == "Docs/Common.md"


def test_wikilink_resolver_aliases() -> None:
    """Verify WikilinkResolver resolves frontmatter aliases."""
    vault = ["Docs/Installation Guide.md"]
    aliases = {"install": "Docs/Installation Guide.md", "quick start": "Docs/Installation Guide.md"}
    resolver = WikilinkResolver(vault_files=vault, aliases_map=aliases)

    path, resolved = resolver.resolve("Install")
    assert resolved is True
    assert path == "Docs/Installation Guide.md"

    path, resolved = resolver.resolve("Quick Start")
    assert resolved is True
    assert path == "Docs/Installation Guide.md"


def test_wikilink_resolver_case_insensitivity() -> None:
    """Verify WikilinkResolver handles case variations."""
    vault = ["Projects/Project Alpha.md"]
    resolver = WikilinkResolver(vault_files=vault)

    path, resolved = resolver.resolve("project alpha")
    assert resolved is True
    assert path == "Projects/Project Alpha.md"

    path, resolved = resolver.resolve("PROJECT ALPHA")
    assert resolved is True
    assert path == "Projects/Project Alpha.md"


def test_wikilink_resolver_unresolved_fallback() -> None:
    """Verify unresolved links return normalized path with .md extension and is_resolved=False."""
    resolver = WikilinkResolver(vault_files=["Existing.md"])

    path, resolved = resolver.resolve("Missing Note")
    assert resolved is False
    assert path == "Missing Note.md"

    path, resolved = resolver.resolve("Subfolder/Another Missing.md")
    assert resolved is False
    assert path == "Subfolder/Another Missing.md"


def test_wikilink_resolver_self_anchor() -> None:
    """Verify [[#Heading]] resolves to the source note itself."""
    resolver = WikilinkResolver()
    path, resolved = resolver.resolve("#Introduction", source_path="Guide.md")
    assert resolved is True
    assert path == "Guide.md"


def test_convenience_resolve_wikilink() -> None:
    """Verify resolve_wikilink function works directly."""
    path, resolved = resolve_wikilink("Note", vault_files=["Folder/Note.md"])
    assert resolved is True
    assert path == "Folder/Note.md"


# ==============================================================================
# 8. Title Extraction Tests
# ==============================================================================


def test_extract_title_from_markdown() -> None:
    """Verify extract_title_from_markdown finds H1 and ignores code comments."""
    content = "```python\n# Comment Not Title\n```\n# True Document Title\nBody content here."
    title = extract_title_from_markdown(content, fallback="Fallback")
    assert title == "True Document Title"


def test_extract_title_from_markdown_fallback() -> None:
    """Verify extract_title_from_markdown uses fallback when no H1 is present."""
    content = "## Only H2 Here\nSome body text."
    title = extract_title_from_markdown(content, fallback="Note Title")
    assert title == "Note Title"


# ==============================================================================
# 9. GraphBuilder End-to-End Pipeline Tests
# ==============================================================================


def test_graph_builder_full_pipeline() -> None:
    """Verify GraphBuilder extracts, resolves, and syncs notes end-to-end."""
    store = SQLiteGraphStore(db_path=":memory:")
    builder = GraphBuilder(
        graph_store=store,
        vault_files=["Notes/Alpha.md", "Notes/Beta.md", "Notes/Gamma.md"],
        aliases_map={"alias_to_beta": "Notes/Beta.md"},
    )

    alpha_content = """---
status: reviewed
tags: [core, architecture]
---
# Alpha Architecture

Alpha connects to [[Beta]] and [[alias_to_beta|Beta Alias]].
It also links to an unresolved [[Future Note]] and #inline_tag.
"""

    node = builder.build_note("Notes/Alpha.md", alpha_content, mtime=1700000000.0)
    assert node.title == "Alpha Architecture"
    assert node.status == "reviewed"
    assert "core" in node.tags
    assert "inline_tag" in node.tags

    # Verify links in SQLite
    outgoing = store.get_outgoing_links("Notes/Alpha.md", edge_type="wikilink")
    targets = {o.target_id for o in outgoing}
    assert "Notes/Beta.md" in targets
    assert "Future Note.md" in targets

    # Unresolved targets before Beta is indexed in nodes table
    unresolved_initial = store.get_unresolved_links()
    assert set(unresolved_initial) == {"Notes/Beta.md", "Future Note.md"}

    # Ingest Notes/Beta.md
    builder.build_note("Notes/Beta.md", "# Beta\nContent of beta note.")

    # Now Notes/Beta.md is in nodes table, leaving only Future Note.md unresolved
    unresolved_after = store.get_unresolved_links()
    assert unresolved_after == ["Future Note.md"]

    # Beta's incoming backlinks
    backlinks_to_beta = store.get_incoming_backlinks("Notes/Beta.md")
    assert len(backlinks_to_beta) >= 1
    assert backlinks_to_beta[0].source_id == "Notes/Alpha.md"


def test_graph_builder_update_and_removal() -> None:
    """Verify updating a note through GraphBuilder updates edges and removal cleans store."""
    store = SQLiteGraphStore(db_path=":memory:")
    builder = GraphBuilder(
        graph_store=store,
        vault_files=["A.md", "B.md", "C.md"],
    )

    # Ingest A linking to B
    builder.build_note("A.md", "# Note A\nLinks to [[B]].")
    assert len(store.get_incoming_backlinks("B.md")) == 1
    assert len(store.get_incoming_backlinks("C.md")) == 0

    # Update A to link to C instead of B
    builder.build_note("A.md", "# Note A\nLinks to [[C]].")
    assert len(store.get_incoming_backlinks("B.md")) == 0
    assert len(store.get_incoming_backlinks("C.md")) == 1

    # Remove A
    builder.remove_note("A.md")
    assert store.count_nodes() == 0
    assert store.count_edges() == 0
    assert len(store.get_incoming_backlinks("C.md")) == 0
