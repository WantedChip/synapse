"""Unit tests for agent note frontmatter schemas and formatting engine."""

from __future__ import annotations

import re
from datetime import datetime

import frontmatter
import pytest
from pydantic import ValidationError

from synapse.write.frontmatter_engine import (
    SYNAPSE_PROVENANCE_KEYS,
    format_agent_note,
    merge_existing_frontmatter,
)
from synapse.write.schema import (
    AgentNoteFrontmatter,
    default_created_timestamp,
    generate_note_id,
    slugify,
)

# ============================================================================
# 1. Schema Validation & Defaults Tests
# ============================================================================


class TestAgentNoteFrontmatterSchema:
    """Tests for AgentNoteFrontmatter Pydantic validation and field defaults."""

    def test_schema_required_fields(self) -> None:
        """Validates that id, source_agent, and source_session are strictly required."""
        # Missing id
        with pytest.raises(ValidationError) as exc_info:
            AgentNoteFrontmatter.model_validate(
                {
                    "source_agent": "claude-code",
                    "source_session": "sess_1",
                }
            )
        assert "id" in str(exc_info.value)

        # Missing source_agent
        with pytest.raises(ValidationError) as exc_info:
            AgentNoteFrontmatter.model_validate(
                {
                    "id": "2026-10-02-1200-test-note",
                    "source_session": "sess_1",
                }
            )
        assert "source_agent" in str(exc_info.value)

        # Missing source_session
        with pytest.raises(ValidationError) as exc_info:
            AgentNoteFrontmatter.model_validate(
                {
                    "id": "2026-10-02-1200-test-note",
                    "source_agent": "claude-code",
                }
            )
        assert "source_session" in str(exc_info.value)

    def test_schema_defaults(self) -> None:
        """Validates that default values are set correctly for optional provenance fields."""
        meta = AgentNoteFrontmatter(
            id="2026-10-02-1200-test-note",
            source_agent="codex",
            source_session="sess_42",
        )
        assert meta.id == "2026-10-02-1200-test-note"
        assert meta.source_agent == "codex"
        assert meta.source_session == "sess_42"
        assert meta.status == "draft"
        assert meta.confidence == "medium"
        assert meta.supersedes is None
        assert meta.superseded_by is None
        assert meta.tags == []
        assert meta.links == []
        assert meta.title is None

        # Verify created timestamp format has ISO 8601 with local offset
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$", meta.created)

    def test_schema_valid_statuses(self) -> None:
        """Validates permitted status values ('draft', 'reviewed', 'superseded')."""
        for valid_status in ("draft", "reviewed", "superseded"):
            meta = AgentNoteFrontmatter(
                id="test-id",
                source_agent="agent",
                source_session="sess",
                status=valid_status,
            )
            assert meta.status == valid_status

        with pytest.raises(ValidationError):
            AgentNoteFrontmatter(
                id="test-id",
                source_agent="agent",
                source_session="sess",
                status="invalid_status",  # type: ignore[arg-type]
            )

    def test_schema_valid_confidence(self) -> None:
        """Validates permitted confidence ratings ('low', 'medium', 'high')."""
        for valid_conf in ("low", "medium", "high"):
            meta = AgentNoteFrontmatter(
                id="test-id",
                source_agent="agent",
                source_session="sess",
                confidence=valid_conf,
            )
            assert meta.confidence == valid_conf

        with pytest.raises(ValidationError):
            AgentNoteFrontmatter(
                id="test-id",
                source_agent="agent",
                source_session="sess",
                confidence="extreme",  # type: ignore[arg-type]
            )

    def test_schema_tags_normalization(self) -> None:
        """Validates normalization of tags (stripping '#', whitespace, and deduplicating)."""
        meta = AgentNoteFrontmatter(
            id="test-id",
            source_agent="agent",
            source_session="sess",
            tags=["#ai", " #rag ", "ai", "memory#note", "#obsidian"],
        )
        assert meta.tags == ["ai", "rag", "memory#note", "obsidian"]

        # String comma-separated tags
        meta2 = AgentNoteFrontmatter.model_validate(
            {
                "id": "test-id",
                "source_agent": "agent",
                "source_session": "sess",
                "tags": "#alpha, beta, #gamma, beta",
            }
        )
        assert meta2.tags == ["alpha", "beta", "gamma"]

    def test_schema_links_normalization(self) -> None:
        """Validates normalization of links into deduplicated wikilink or target strings."""
        meta = AgentNoteFrontmatter(
            id="test-id",
            source_agent="agent",
            source_session="sess",
            links=["[[Knowledge Graph]]", "[[Knowledge Graph]]", "Vector Index"],
        )
        assert meta.links == ["[[Knowledge Graph]]", "Vector Index"]

        # Wikilink extraction from string
        meta2 = AgentNoteFrontmatter.model_validate(
            {
                "id": "test-id",
                "source_agent": "agent",
                "source_session": "sess",
                "links": "Refer to [[Note A]] and [[Note B]]",
            }
        )
        assert meta2.links == ["[[Note A]]", "[[Note B]]"]

    def test_schema_created_timestamp_coercion(self) -> None:
        """Validates coercion of datetime objects into ISO 8601 strings with timezone."""
        dt = datetime(2026, 6, 22, 14, 32, 0)
        meta = AgentNoteFrontmatter(
            id="test-id",
            source_agent="agent",
            source_session="sess",
            created=dt,  # type: ignore[arg-type]
        )
        assert meta.created.startswith("2026-06-22T14:32:00")
        assert "+" in meta.created or "-" in meta.created

    def test_schema_extra_attributes_preserved(self) -> None:
        """Validates that extra='allow' preserves arbitrary user/Dataview properties."""
        meta = AgentNoteFrontmatter.model_validate(
            {
                "id": "test-id",
                "source_agent": "agent",
                "source_session": "sess",
                "dataview_property": "active",
                "custom_score": 98.5,
                "user_author": "Alice",
            }
        )
        dump = meta.model_dump()
        assert dump["dataview_property"] == "active"
        assert dump["custom_score"] == 98.5
        assert dump["user_author"] == "Alice"


# ============================================================================
# 2. Note ID Generation Tests
# ============================================================================


class TestNoteIdGeneration:
    """Tests for slugify and generate_note_id helper functions."""

    def test_slugify_basic(self) -> None:
        """Tests basic slugification behavior."""
        assert slugify("FAIN Citation Fix") == "fain-citation-fix"
        assert slugify("Simple Note") == "simple-note"
        assert slugify("  Extra   Whitespace  ") == "extra-whitespace"

    def test_slugify_special_characters(self) -> None:
        """Tests removing illegal characters and collapsing hyphens."""
        assert slugify("What Is RAG? (Retrieval-Augmented Generation) & Memory!") == (
            "what-is-rag-retrieval-augmented-generation-memory"
        )
        assert slugify("Note---With---Hyphens") == "note-with-hyphens"
        assert slugify("symbols!@#$%^&*()_+{}[]:;<>,.?/") == "symbols"

    def test_slugify_empty_fallback(self) -> None:
        """Tests fallback when input has no alphanumeric characters."""
        assert slugify("") == "note"
        assert slugify("   ") == "note"
        assert slugify("!@#$%^") == "note"

    def test_generate_note_id_with_timestamp(self) -> None:
        """Tests deterministic note ID generation with a provided datetime."""
        dt = datetime(2026, 10, 2, 11, 45)
        note_id = generate_note_id("FAIN Citation Fix", now=dt)
        assert note_id == "2026-10-02-1145-fain-citation-fix"

    def test_generate_note_id_default_now(self) -> None:
        """Tests generating note ID using the current time."""
        note_id = generate_note_id("Automated Agent Capture")
        pattern = r"^\d{4}-\d{2}-\d{2}-\d{4}-automated-agent-capture$"
        assert re.match(pattern, note_id)

    def test_default_created_timestamp(self) -> None:
        """Tests default created timestamp generator."""
        ts = default_created_timestamp()
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$", ts)


# ============================================================================
# 3. Note Formatting with YAML Serialization Tests
# ============================================================================


class TestFormatAgentNote:
    """Tests for format_agent_note markdown serialization."""

    def test_format_agent_note_standard(self) -> None:
        """Tests standard note formatting with YAML frontmatter, title, body, and reasoning."""
        meta = AgentNoteFrontmatter(
            id="2026-06-22-1432-fain-citation-fix",
            created="2026-06-22T14:32:00+05:30",
            source_agent="claude-code",
            source_session="sess_8f3a",
            status="draft",
            supersedes=None,
            superseded_by=None,
            confidence="medium",
            tags=["fain", "literature-review", "citation-fix"],
            links=["[[FAIN Literature Review]]", "[[Author Attribution Issues]]"],
        )

        title = "FAIN Citation Fix"
        content = "Corrected reference citation [14] to Johnson et al. (2024)."
        reasoning = "Verified author attribution against CrossRef API and primary source."

        note_str = format_agent_note(
            title=title,
            content=content,
            reasoning=reasoning,
            metadata=meta,
        )

        # Structure checks
        assert note_str.startswith("---\n")
        assert f"# {title}" in note_str
        assert "## What changed" in note_str
        assert content in note_str
        assert "## Why (agent's reasoning)" in note_str
        assert reasoning in note_str

        # Parse back with python-frontmatter to verify valid YAML
        post = frontmatter.loads(note_str)
        assert post.metadata["id"] == "2026-06-22-1432-fain-citation-fix"
        assert post.metadata["created"] == "2026-06-22T14:32:00+05:30"
        assert post.metadata["source_agent"] == "claude-code"
        assert post.metadata["source_session"] == "sess_8f3a"
        assert post.metadata["status"] == "draft"
        assert post.metadata["confidence"] == "medium"
        assert post.metadata["tags"] == ["fain", "literature-review", "citation-fix"]
        assert post.metadata["links"] == [
            "[[FAIN Literature Review]]",
            "[[Author Attribution Issues]]",
        ]

    def test_format_agent_note_with_explicit_what_changed(self) -> None:
        """Tests formatting when what_changed summary is explicitly distinguished from body."""
        meta = AgentNoteFrontmatter(
            id="2026-10-02-1200-transformer-overview",
            source_agent="codex",
            source_session="sess_12",
        )

        title = "Transformer Attention Mechanics"
        content = (
            "Self-attention calculates pairwise affinity scores between query and key vectors."
        )
        what_changed = "Initial synthesis of multi-head scaled dot-product attention."
        reasoning = "Documenting architectural components for retrieval system."

        note_str = format_agent_note(
            title=title,
            content=content,
            reasoning=reasoning,
            metadata=meta,
            what_changed=what_changed,
        )

        assert f"# {title}" in note_str
        assert content in note_str
        assert "## What changed\n\n" + what_changed in note_str
        assert "## Why (agent's reasoning)\n\n" + reasoning in note_str

    def test_format_agent_note_wikilinks_quoted_in_yaml(self) -> None:
        """Ensures wikilinks with square brackets like [[Target]] serialize without YAML errors."""
        meta = AgentNoteFrontmatter(
            id="link-test",
            source_agent="agent",
            source_session="sess",
            links=["[[Complex Note: With Colon]]", "[[Standard Note]]"],
        )
        note_str = format_agent_note("Link Test", "Content", "Reason", meta)

        # Check raw YAML parses cleanly
        post = frontmatter.loads(note_str)
        assert post.metadata["links"] == ["[[Complex Note: With Colon]]", "[[Standard Note]]"]

    def test_format_agent_note_preserves_custom_attributes(self) -> None:
        """Ensures custom frontmatter attributes are emitted into the YAML header."""
        meta = AgentNoteFrontmatter.model_validate(
            {
                "id": "custom-attr-test",
                "source_agent": "agent",
                "source_session": "sess",
                "dataview_property": "completed",
                "custom_score": 100,
            }
        )
        note_str = format_agent_note("Custom Attr", "Content", "Reason", meta)
        post = frontmatter.loads(note_str)
        assert post.metadata["dataview_property"] == "completed"
        assert post.metadata["custom_score"] == 100


# ============================================================================
# 4. Non-Destructive Frontmatter Merging Tests
# ============================================================================


class TestMergeExistingFrontmatter:
    """Tests for non-destructive frontmatter merging."""

    def test_merge_preserves_user_properties(self) -> None:
        """Ensures all pre-existing user Dataview/custom properties remain intact."""
        existing_doc = """---
title: Original Note Title
author: Jane Doe
dataview_js: true
rating: 5
tags:
  - original-tag
  - obsidian
status: draft
---

# Original Note Title

This is the original body of the note that must be preserved.
"""
        agent_updates = {
            "status": "reviewed",
            "confidence": "high",
            "source_agent": "claude-code",
            "source_session": "sess_99",
            "tags": ["reviewed-2026"],
        }

        merged = merge_existing_frontmatter(existing_doc, agent_updates)

        post = frontmatter.loads(merged)
        # User properties preserved
        assert post.metadata["author"] == "Jane Doe"
        assert post.metadata["dataview_js"] is True
        assert post.metadata["rating"] == 5

        # Synapse provenance updated
        assert post.metadata["status"] == "reviewed"
        assert post.metadata["confidence"] == "high"
        assert post.metadata["source_agent"] == "claude-code"
        assert post.metadata["source_session"] == "sess_99"

        # Tags merged non-destructively
        assert post.metadata["tags"] == ["original-tag", "obsidian", "reviewed-2026"]

        # Body preserved exactly
        assert "# Original Note Title" in post.content
        assert "This is the original body of the note that must be preserved." in post.content

    def test_merge_safely_ignores_unauthorized_keys(self) -> None:
        """Ensures updates cannot corrupt or overwrite non-provenance user keys."""
        existing_doc = """---
author: Alice
editor: Bob
status: draft
---
Body text.
"""
        # Malicious or unintended attempt to overwrite user keys
        agent_updates = {
            "status": "reviewed",
            "author": "Mallory",
            "editor": "Eve",
        }

        merged = merge_existing_frontmatter(existing_doc, agent_updates)
        post = frontmatter.loads(merged)

        # Status updated because it is a provenance key
        assert post.metadata["status"] == "reviewed"
        # User keys author and editor are untouched
        assert post.metadata["author"] == "Alice"
        assert post.metadata["editor"] == "Bob"

    def test_merge_links_combines_user_and_agent_links(self) -> None:
        """Ensures links from both user and agent are merged and deduplicated."""
        existing_doc = """---
links:
  - "[[Existing Note A]]"
  - "[[Shared Note]]"
---
Content.
"""
        agent_updates = {
            "links": ["[[Shared Note]]", "[[New Agent Note]]"],
        }

        merged = merge_existing_frontmatter(existing_doc, agent_updates)
        post = frontmatter.loads(merged)

        assert post.metadata["links"] == [
            "[[Existing Note A]]",
            "[[Shared Note]]",
            "[[New Agent Note]]",
        ]

    def test_merge_created_timestamp_preserves_original(self) -> None:
        """Ensures existing creation timestamp is never overwritten on edit."""
        existing_doc = """---
created: '2025-01-01T10:00:00+00:00'
status: draft
---
Body.
"""
        agent_updates = {
            "created": "2026-10-02T12:00:00+00:00",
            "status": "reviewed",
        }

        merged = merge_existing_frontmatter(existing_doc, agent_updates)
        post = frontmatter.loads(merged)

        assert post.metadata["created"] == "2025-01-01T10:00:00+00:00"
        assert post.metadata["status"] == "reviewed"

    def test_merge_with_agent_frontmatter_instance(self) -> None:
        """Ensures AgentNoteFrontmatter Pydantic instances can be passed as agent_updates."""
        existing_doc = """---
author: Scientist
status: draft
---
Original findings.
"""
        meta = AgentNoteFrontmatter(
            id="2026-10-02-1200-findings",
            source_agent="ollama-local",
            source_session="sess_local",
            status="reviewed",
            confidence="high",
        )

        merged = merge_existing_frontmatter(existing_doc, meta)
        post = frontmatter.loads(merged)

        assert post.metadata["author"] == "Scientist"
        assert post.metadata["status"] == "reviewed"
        assert post.metadata["confidence"] == "high"
        assert post.metadata["source_agent"] == "ollama-local"
        assert post.metadata["source_session"] == "sess_local"


# ============================================================================
# 5. Edge Cases & Resilience Tests
# ============================================================================


class TestFrontmatterEngineEdgeCases:
    """Tests for edge cases, missing frontmatter, and malformed YAML recovery."""

    def test_merge_note_without_existing_frontmatter(self) -> None:
        """Tests injecting frontmatter into a note that previously had none."""
        raw_markdown = """# Plain Note Without Frontmatter

This is a plain note created by a user without any YAML block.
It contains bullet points:
- Item 1
- Item 2
"""
        agent_updates = {
            "id": "2026-10-02-1200-plain-note",
            "status": "draft",
            "source_agent": "codex",
            "source_session": "sess_1",
            "confidence": "medium",
        }

        merged = merge_existing_frontmatter(raw_markdown, agent_updates)

        assert merged.startswith("---\n")
        post = frontmatter.loads(merged)
        assert post.metadata["id"] == "2026-10-02-1200-plain-note"
        assert post.metadata["status"] == "draft"
        assert post.metadata["source_agent"] == "codex"
        assert post.metadata["source_session"] == "sess_1"

        # Check body preserved
        assert "# Plain Note Without Frontmatter" in post.content
        assert "- Item 1" in post.content

    def test_merge_empty_content(self) -> None:
        """Tests merging into completely empty or whitespace-only documents."""
        agent_updates = {
            "status": "draft",
            "source_agent": "claude",
            "source_session": "sess_0",
        }
        merged = merge_existing_frontmatter("", agent_updates)
        assert merged.startswith("---\n")
        assert merged.endswith("---\n")

        post = frontmatter.loads(merged)
        assert post.metadata["status"] == "draft"
        assert post.metadata["source_agent"] == "claude"

    def test_merge_malformed_frontmatter_syntax_error(self) -> None:
        """Tests handling malformed YAML syntax between frontmatter delimiters gracefully."""
        malformed_doc = """---
unclosed_bracket: [invalid yaml syntax here...
another: {broken dict: :::
---

# Surviving Content

The frontmatter above had severe YAML syntax errors, but this body must survive.
"""
        agent_updates = {
            "status": "draft",
            "source_agent": "repair-agent",
            "source_session": "sess_repair",
        }

        merged = merge_existing_frontmatter(malformed_doc, agent_updates)

        # Output must be valid, well-formed YAML
        post = frontmatter.loads(merged)
        assert post.metadata["status"] == "draft"
        assert post.metadata["source_agent"] == "repair-agent"

        # Body survived
        assert "# Surviving Content" in post.content
        assert "this body must survive." in post.content

    def test_merge_malformed_frontmatter_unclosed_delimiter(self) -> None:
        """Tests handling frontmatter with opening --- but no closing delimiter."""
        unclosed_doc = """---
title: Note with missing closing delimiter
Some line that looks like content
"""
        agent_updates = {
            "status": "draft",
            "source_agent": "agent",
            "source_session": "sess",
        }

        merged = merge_existing_frontmatter(unclosed_doc, agent_updates)
        post = frontmatter.loads(merged)
        assert post.metadata["status"] == "draft"
        assert post.metadata["source_agent"] == "agent"

    def test_synapse_provenance_keys_completeness(self) -> None:
        """Validates that SYNAPSE_PROVENANCE_KEYS contains all expected fields."""
        expected = {
            "id",
            "created",
            "source_agent",
            "source_session",
            "status",
            "supersedes",
            "superseded_by",
            "confidence",
            "tags",
            "links",
        }
        assert SYNAPSE_PROVENANCE_KEYS == expected
