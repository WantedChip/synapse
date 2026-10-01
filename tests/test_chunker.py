"""Unit tests for frontmatter parsing, metadata normalization, and markdown chunker."""

from __future__ import annotations

from synapse.indexer.chunker import (
    MarkdownChunker,
    chunk_markdown,
    count_tokens,
)
from synapse.indexer.frontmatter import (
    normalize_aliases,
    normalize_links,
    normalize_metadata,
    normalize_status,
    normalize_tags,
    parse_frontmatter,
)
from synapse.models import NoteMetadata


class TestTokenCounting:
    """Tests for count_tokens estimation function."""

    def test_empty_and_whitespace(self) -> None:
        assert count_tokens("") == 0
        assert count_tokens("   \n\t  ") == 0

    def test_simple_text(self) -> None:
        text = "Hello, world! This is a test."
        tokens = count_tokens(text)
        assert tokens > 0
        # Text has 7 words/punctuation units; char estimate is (29+3)//4 = 8
        assert tokens == 9

    def test_unbroken_long_string(self) -> None:
        # A single unbroken string of 400 characters
        long_str = "a" * 400
        tokens = count_tokens(long_str)
        # Should be estimated via character count (400+3)//4 = 100
        assert tokens == 100


class TestFrontmatterParsing:
    """Tests for parse_frontmatter and metadata normalizers."""

    def test_normalize_tags(self) -> None:
        assert normalize_tags(None) == []
        assert normalize_tags("") == []
        # List of tags with leading # and duplicates
        assert normalize_tags(["#ai", "machine-learning", "#ai", "nlp"]) == [
            "ai",
            "machine-learning",
            "nlp",
        ]
        # Comma-separated tags
        assert normalize_tags("#ml, #deep-learning, data") == [
            "ml",
            "deep-learning",
            "data",
        ]
        # Space-separated hashtag string
        assert normalize_tags("#obsidian #git #pkm") == ["obsidian", "git", "pkm"]
        # Single string
        assert normalize_tags("solo") == ["solo"]

    def test_normalize_links(self) -> None:
        assert normalize_links(None) == []
        assert normalize_links("") == []
        # Wikilinks extracted from string
        raw_str = "See [[Architecture Overview]] and [[Storage Design|Storage]]"
        links = normalize_links(raw_str)
        assert links == [
            "[[Architecture Overview]]",
            "[[Storage Design|Storage]]",
        ]
        # List of links
        assert normalize_links(["[[Note A]]", "[[Note B]]", "[[Note A]]"]) == [
            "[[Note A]]",
            "[[Note B]]",
        ]
        # Comma-separated non-wikilink strings
        assert normalize_links("note1, note2") == ["note1", "note2"]

    def test_normalize_aliases(self) -> None:
        assert normalize_aliases(None) == []
        assert normalize_aliases("") == []
        assert normalize_aliases(["Alias 1", "Alias 2"]) == [
            "Alias 1",
            "Alias 2",
        ]
        assert normalize_aliases("Alias A, Alias B") == ["Alias A", "Alias B"]
        assert normalize_aliases("Single Alias") == ["Single Alias"]

    def test_normalize_status(self) -> None:
        assert normalize_status(None) == "draft"
        assert normalize_status("") == "draft"
        assert normalize_status("DRAFT") == "draft"
        assert normalize_status("REVIEWED") == "reviewed"
        assert normalize_status("SUPERSEDED") == "superseded"
        assert normalize_status("in-progress") == "in-progress"

    def test_normalize_metadata_fallbacks_and_extras(self) -> None:
        raw = {
            "title": "Normalized Note",
            "tag": "singular_tag",
            "link": "[[Target Note]]",
            "alias": "Alt Title",
            "status": "reviewed",
            "custom_number": 42,
            "custom_dict": {"k": "v"},
        }
        meta = normalize_metadata(raw)
        assert meta.title == "Normalized Note"
        assert meta.tags == ["singular_tag"]
        assert meta.links == ["[[Target Note]]"]
        assert meta.aliases == ["Alt Title"]
        assert meta.status == "reviewed"
        assert meta.__pydantic_extra__ is not None
        assert meta.__pydantic_extra__["custom_number"] == 42
        assert meta.__pydantic_extra__["custom_dict"] == {"k": "v"}

    def test_parse_frontmatter_valid(self) -> None:
        content = """---
id: note-001
title: Design Document
tags: [architecture, "#sync"]
links: ["[[Database Schema]]"]
aliases: ["Spec V1"]
status: reviewed
confidence: high
---
# Design Document

This is the document body content.
"""
        meta, body = parse_frontmatter(content)
        assert meta.id == "note-001"
        assert meta.title == "Design Document"
        assert meta.tags == ["architecture", "sync"]
        assert meta.links == ["[[Database Schema]]"]
        assert meta.aliases == ["Spec V1"]
        assert meta.status == "reviewed"
        assert meta.confidence == "high"
        assert "---" not in body
        assert body.strip().startswith("# Design Document")

    def test_parse_frontmatter_malformed_recovers_body(self) -> None:
        # Invalid YAML with unclosed brackets
        content = """---
title: [unclosed list
tags: {broken: yaml
status: invalid
---
# Main Content Header

Here is the body that must be salvaged despite broken frontmatter.
"""
        meta, body = parse_frontmatter(content)
        # Should gracefully fallback to default metadata without raising
        assert meta.status == "draft"
        assert meta.tags == []
        # The body should be isolated and stripped of the broken frontmatter block
        assert "---" not in body
        assert body.strip().startswith("# Main Content Header")
        assert "Here is the body that must be salvaged" in body

    def test_parse_frontmatter_no_frontmatter(self) -> None:
        content = "# Just Markdown\n\nNo frontmatter delimiters in this note."
        meta, body = parse_frontmatter(content)
        assert meta.status == "draft"
        assert meta.tags == []
        assert body == content

    def test_parse_frontmatter_unclosed_delimiter(self) -> None:
        content = "---\ntitle: Missing closing delimiter\n\n# Body"
        meta, body = parse_frontmatter(content)
        # When closing delimiter is missing, treated as raw content
        assert meta.status == "draft"
        assert body == content


class TestMarkdownChunkerEdgeCases:
    """Tests for MarkdownChunker edge cases (empty files, no headers, malformed frontmatter)."""

    def test_empty_content(self) -> None:
        assert chunk_markdown("") == []
        assert chunk_markdown("   \n\n\t  ") == []

    def test_frontmatter_only_empty_body(self) -> None:
        content = """---
title: Frontmatter Only
tags: [tag1, tag2]
---
"""
        chunks = chunk_markdown(content, note_path="notes/empty.md")
        assert chunks == []

    def test_document_with_no_headers_small(self) -> None:
        content = """This is a note with no headers at all.
It consists of two short paragraphs discussing concepts.

Second paragraph continues the thought.
"""
        chunks = chunk_markdown(content, note_path="notes/no_headers.md")
        assert len(chunks) == 1
        chunk = chunks[0]
        assert chunk.id == "notes/no_headers.md#0"
        assert chunk.chunk_index == 0
        assert chunk.header is None
        assert chunk.metadata["header_path"] is None
        assert chunk.metadata["note_path"] == "notes/no_headers.md"
        assert chunk.metadata["status"] == "draft"
        assert chunk.start_line == 1
        assert "This is a note with no headers" in chunk.content

    def test_document_with_no_headers_large_splits_with_overlap(self) -> None:
        # Generate 1500 tokens of paragraphs without any headers
        paras = [
            f"Paragraph {i} has detailed explanatory sentences for knowledge retrieval testing."
            for i in range(50)
        ]
        content = "\n\n".join(paras)
        chunks = chunk_markdown(
            content,
            note_path="notes/large_no_headers.md",
            max_tokens=300,
            overlap_tokens=30,
        )
        assert len(chunks) > 1
        for idx, chunk in enumerate(chunks):
            assert chunk.header is None
            assert chunk.metadata["header_path"] is None
            assert chunk.chunk_index == idx
            assert chunk.token_count is not None
            assert chunk.token_count <= 300

        # Verify consecutive chunks have overlapping content
        for i in range(len(chunks) - 1):
            curr_words = set(chunks[i].content.split())
            next_words = set(chunks[i + 1].content.split())
            assert len(curr_words.intersection(next_words)) > 0

    def test_malformed_frontmatter_chunks_cleanly(self) -> None:
        content = """---
tags: [unclosed
title: {broken
---
# Salvaged Section

Content under the salvaged header.
"""
        chunks = chunk_markdown(content, note_path="notes/malformed.md")
        assert len(chunks) == 1
        chunk = chunks[0]
        assert chunk.header == "Salvaged Section"
        assert chunk.metadata["header_path"] == "Salvaged Section"
        assert chunk.metadata["status"] == "draft"
        assert chunk.metadata["frontmatter_tags"] == []
        assert "---" not in chunk.content
        assert "Salvaged Section" in chunk.content


class TestHeaderHierarchyAndBreadcrumbs:
    """Tests for heading hierarchy traversal and breadcrumb preservation."""

    def test_nested_headers_hierarchy(self) -> None:
        content = """# Note Title

Intro under title.

## Section 1

Content under section 1.

### Subsection 1.1

Detailed notes in 1.1.

### Subsection 1.2

Detailed notes in 1.2.

## Section 2

Content under section 2.
"""
        chunks = chunk_markdown(content, note_path="notes/hierarchy.md")
        assert len(chunks) == 5

        # Chunk 0: H1
        assert chunks[0].header == "Note Title"
        assert chunks[0].metadata["header_path"] == "Note Title"

        # Chunk 1: H1 > H2
        assert chunks[1].header == "Note Title > Section 1"
        assert chunks[1].metadata["header_path"] == "Note Title > Section 1"

        # Chunk 2: H1 > H2 > H3
        assert chunks[2].header == "Note Title > Section 1 > Subsection 1.1"
        assert chunks[2].metadata["header_path"] == "Note Title > Section 1 > Subsection 1.1"

        # Chunk 3: H1 > H2 > H3
        assert chunks[3].header == "Note Title > Section 1 > Subsection 1.2"
        assert chunks[3].metadata["header_path"] == "Note Title > Section 1 > Subsection 1.2"

        # Chunk 4: H1 > H2 (Subsection 1.2 properly popped)
        assert chunks[4].header == "Note Title > Section 2"
        assert chunks[4].metadata["header_path"] == "Note Title > Section 2"

    def test_preamble_before_headers(self) -> None:
        content = """This is preamble text before any header appears.
It introduces the topic.

# First Header

Content in first header.
"""
        chunks = chunk_markdown(content, note_path="notes/preamble.md")
        assert len(chunks) == 2
        # Preamble has no header
        assert chunks[0].header is None
        assert chunks[0].metadata["header_path"] is None
        assert "This is preamble text" in chunks[0].content

        # First header
        assert chunks[1].header == "First Header"
        assert chunks[1].metadata["header_path"] == "First Header"

    def test_jumping_heading_levels(self) -> None:
        # Jump from H1 straight to H3, then to H4, then back to H1
        content = """# Root

Root text.

### Deep Subsection

Skipped H2.

#### Deeper

Level 4.

# Second Root

Back to level 1.
"""
        chunks = chunk_markdown(content, note_path="notes/jump.md")
        assert len(chunks) == 4
        assert chunks[0].header == "Root"
        assert chunks[1].header == "Root > Deep Subsection"
        assert chunks[2].header == "Root > Deep Subsection > Deeper"
        assert chunks[3].header == "Second Root"

    def test_comment_inside_code_not_parsed_as_heading(self) -> None:
        content = """# Python Guide

```python
# This is a comment inside a code block, not a heading!
def compute():
    # Another comment
    return 1
```

## Real Next Section

Body text.
"""
        chunks = chunk_markdown(content, note_path="notes/code_comments.md")
        assert len(chunks) == 2
        assert chunks[0].header == "Python Guide"
        assert chunks[1].header == "Python Guide > Real Next Section"
        # Ensure the comment was preserved inside the code block
        assert "# This is a comment" in chunks[0].content


class TestAtomicBlockPreservationAndTokenSplitting:
    """Tests ensuring code blocks, tables, and lists are not cut in half mid-block."""

    def test_code_block_kept_whole_when_section_splits(self) -> None:
        # Text + code block + text where total tokens exceed max_tokens,
        # but code block itself fits in max_tokens
        code_lines = [f"    var_{i} = {i} * 10" for i in range(12)]
        code_block = "```python\ndef compute():\n" + "\n".join(code_lines) + "\n    return 0\n```"

        content = f"""# Section With Code

Here is the intro paragraph explaining the algorithm in detail.
It has multiple sentences to provide context. Sentence three is here.

{code_block}

Here is the concluding paragraph describing runtime performance and memory footprint.
Another sentence wraps it up.
"""
        # Set max_tokens low enough to force split
        chunks = chunk_markdown(
            content,
            note_path="notes/code_split.md",
            max_tokens=90,
            overlap_tokens=20,
        )
        assert len(chunks) >= 2

        # Check that the code block is completely intact in one of the chunks
        code_chunks = [c for c in chunks if "def compute():" in c.content]
        assert len(code_chunks) >= 1
        for cc in code_chunks:
            # Must contain both opening and closing fences
            assert "```python" in cc.content
            assert cc.content.count("```") >= 2
            # Must contain all variables
            assert "var_0" in cc.content
            assert "var_11" in cc.content

    def test_table_kept_whole_when_section_splits(self) -> None:
        table = """| ID | Metric | Status |
| --- | --- | --- |
| 1 | Latency | Pass |
| 2 | Throughput | Pass |
| 3 | Memory | Pass |"""

        content = f"""# Table Section

First paragraph with introductory text explaining what the table shows.
Additional sentence for padding. Another sentence here.

{table}

Final paragraph discussing the conclusions drawn from the benchmark numbers above.
More closing remarks.
"""
        chunks = chunk_markdown(
            content,
            note_path="notes/table_split.md",
            max_tokens=80,
            overlap_tokens=20,
        )
        assert len(chunks) >= 2

        table_chunks = [c for c in chunks if "| Metric |" in c.content]
        assert len(table_chunks) >= 1
        for tc in table_chunks:
            assert "| ID |" in tc.content
            assert "| 1 |" in tc.content
            assert "| 3 |" in tc.content

    def test_list_kept_whole_when_section_splits(self) -> None:
        list_block = """- Item A: first priority task
- Item B: second priority task
- Item C: third priority task
- Item D: fourth priority task"""

        content = f"""# List Section

Introduction paragraph describing the task list and requirements for the sprint.
Multiple sentences are provided.

{list_block}

Conclusion paragraph reviewing the timeline and deliverables for the milestones.
Another sentence follows.
"""
        chunks = chunk_markdown(
            content,
            note_path="notes/list_split.md",
            max_tokens=80,
            overlap_tokens=20,
        )
        assert len(chunks) >= 2

        list_chunks = [c for c in chunks if "- Item A:" in c.content]
        assert len(list_chunks) >= 1
        for lc in list_chunks:
            assert "- Item A:" in lc.content
            assert "- Item D:" in lc.content

    def test_oversized_code_block_splits_safely(self) -> None:
        # A huge code block (e.g. 50 lines) that cannot fit within max_tokens
        lines = [f"    line_{i} = do_something({i})" for i in range(50)]
        code_block = (
            "```python\ndef large_pipeline():\n" + "\n".join(lines) + "\n    return True\n```"
        )

        content = f"# Huge Code\n\n{code_block}"
        chunks = chunk_markdown(
            content,
            note_path="notes/huge_code.md",
            max_tokens=60,
            overlap_tokens=10,
        )
        assert len(chunks) > 1
        for idx, c in enumerate(chunks):
            assert c.token_count is not None
            assert c.token_count <= 60, f"Chunk {idx} exceeded max_tokens: {c.token_count}"

    def test_oversized_table_splits_safely(self) -> None:
        # A large table that cannot fit within max_tokens
        rows = [f"| Entry {i} | Value {i} | Category |" for i in range(40)]
        table = "| Entry | Value | Category |\n| --- | --- | --- |\n" + "\n".join(rows)

        content = f"# Huge Table\n\n{table}"
        chunks = chunk_markdown(
            content,
            note_path="notes/huge_table.md",
            max_tokens=70,
            overlap_tokens=10,
        )
        assert len(chunks) > 1
        for idx, c in enumerate(chunks):
            assert c.token_count is not None
            assert c.token_count <= 70, f"Chunk {idx} exceeded max_tokens: {c.token_count}"
            if idx > 0:
                assert "| Entry |" in c.content

    def test_oversized_list_splits_safely(self) -> None:
        # A large list that cannot fit within max_tokens
        items = [f"- [ ] Todo item number {i} with specific actionable details" for i in range(40)]
        content = "# Huge List\n\n" + "\n".join(items)

        chunks = chunk_markdown(
            content,
            note_path="notes/huge_list.md",
            max_tokens=70,
            overlap_tokens=10,
        )
        assert len(chunks) > 1
        for idx, c in enumerate(chunks):
            assert c.token_count is not None
            assert c.token_count <= 70, f"Chunk {idx} exceeded max_tokens: {c.token_count}"


class TestChunkMetadataAndLineTracking:
    """Tests for chunk metadata attributes, line numbers, and custom parameters."""

    def test_metadata_fields_attached_to_chunks(self) -> None:
        content = """---
id: note-456
title: Note Title
tags: [synapse, test]
status: reviewed
---
# Main Header

Paragraph in main header.
"""
        chunks = chunk_markdown(content, note_path="vault/spec.md")
        assert len(chunks) == 1
        chunk = chunks[0]

        assert chunk.id == "vault/spec.md#0"
        assert chunk.note_path == "vault/spec.md"
        assert chunk.chunk_index == 0
        assert chunk.header == "Main Header"
        assert chunk.token_count is not None
        assert chunk.token_count > 0

        # Check chunk.metadata dict keys
        meta_dict = chunk.metadata
        assert meta_dict["note_path"] == "vault/spec.md"
        assert meta_dict["chunk_index"] == 0
        assert meta_dict["header_path"] == "Main Header"
        assert meta_dict["token_count"] == chunk.token_count
        assert meta_dict["frontmatter_tags"] == ["synapse", "test"]
        assert meta_dict["status"] == "reviewed"

    def test_line_number_tracking(self) -> None:
        content = """---
title: Sample
tags: [tag]
---
# Header One

Line 6 of file.
Line 7 of file.

## Header Two

Line 11 of file.
"""
        chunks = chunk_markdown(content, note_path="notes/lines.md")
        assert len(chunks) == 2

        # Header One starts at line 5 (after frontmatter), ends around line 8
        assert chunks[0].start_line == 5
        assert chunks[0].end_line is not None
        assert chunks[0].end_line >= 7

        # Header Two starts at line 10
        assert chunks[1].start_line == 10
        assert chunks[1].end_line is not None
        assert chunks[1].end_line >= 11

    def test_custom_markdown_chunker_instance(self) -> None:
        chunker = MarkdownChunker(max_tokens=100, overlap_tokens=15)
        assert chunker.max_tokens == 100
        assert chunker.overlap_tokens == 15

        custom_meta = NoteMetadata(
            id="custom-meta-1",
            status="superseded",
            tags=["custom-tag"],
        )
        content = "# Custom Header\n\nContent for custom chunker."
        chunks = chunker.chunk(
            content=content,
            note_path="notes/custom.md",
            metadata=custom_meta,
        )
        assert len(chunks) == 1
        assert chunks[0].metadata["status"] == "superseded"
        assert chunks[0].metadata["frontmatter_tags"] == ["custom-tag"]
