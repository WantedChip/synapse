"""Frontmatter serialization, note formatting, and non-destructive metadata merging."""

from __future__ import annotations

import logging
from typing import Any

import frontmatter
import yaml

from synapse.indexer.frontmatter import (
    FRONTMATTER_DELIMITER_PATTERN,
    normalize_links,
    normalize_tags,
)
from synapse.write.schema import AgentNoteFrontmatter

logger = logging.getLogger(__name__)

# Canonical Synapse-governed provenance keys that agents are authorized to update
SYNAPSE_PROVENANCE_KEYS: frozenset[str] = frozenset(
    {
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
)


def format_agent_note(
    title: str,
    content: str,
    reasoning: str,
    metadata: AgentNoteFrontmatter,
    *,
    what_changed: str | None = None,
) -> str:
    """Format an agent-authored note with YAML frontmatter, title, body, and reasoning sections.

    Delimits frontmatter with '---', renders the title as an H1 heading, emits the
    main content body (under '## What changed' or preceding it if what_changed is given),
    and appends '## Why (agent's reasoning)'.

    Args:
        title: Note title.
        content: Main content body of the note or change description.
        reasoning: Agent's rationale for creating or editing the note.
        metadata: Validated AgentNoteFrontmatter instance.
        what_changed: Optional specific delta summary; if omitted, content is placed
            under '## What changed'.

    Returns:
        Standardized markdown document ready for Obsidian storage.
    """
    raw_meta = metadata.model_dump(mode="python")

    # Order keys logically for human-readable Obsidian frontmatter
    ordered_keys = [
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
    ]
    if raw_meta.get("title") is not None:
        ordered_keys.insert(1, "title")

    ordered_dict: dict[str, Any] = {}
    for k in ordered_keys:
        if k in raw_meta:
            ordered_dict[k] = raw_meta[k]

    # Append any custom user/Dataview fields preserved via extra="allow"
    for k, v in raw_meta.items():
        if k not in ordered_dict:
            ordered_dict[k] = v

    yaml_header = yaml.safe_dump(
        ordered_dict,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )

    clean_title = title.strip()
    clean_content = content.strip()
    clean_reasoning = reasoning.strip()

    sections: list[str] = [f"---\n{yaml_header}---"]

    if clean_title:
        sections.append(f"# {clean_title}")

    if what_changed is not None:
        clean_what_changed = what_changed.strip()
        if clean_content:
            sections.append(clean_content)
        if clean_what_changed:
            sections.append(f"## What changed\n\n{clean_what_changed}")
        else:
            sections.append("## What changed")
    else:
        # Standard layout: content is the body under '## What changed'
        if clean_content:
            sections.append(f"## What changed\n\n{clean_content}")
        else:
            sections.append("## What changed")

    if clean_reasoning:
        sections.append(f"## Why (agent's reasoning)\n\n{clean_reasoning}")
    else:
        sections.append("## Why (agent's reasoning)")

    return "\n\n".join(sections) + "\n"


def merge_existing_frontmatter(
    existing_content: str,
    agent_updates: dict[str, Any] | AgentNoteFrontmatter,
    *,
    allowed_keys: set[str] | frozenset[str] = SYNAPSE_PROVENANCE_KEYS,
) -> str:
    """Non-destructively merge agent provenance updates into an existing note's frontmatter.

    Preserves all pre-existing user frontmatter keys (Dataview attributes, dates,
    templates, custom properties). Updates only authorized Synapse provenance keys.
    Handles notes without pre-existing frontmatter or with malformed frontmatter gracefully.

    Args:
        existing_content: Existing raw markdown note content.
        agent_updates: Updates to apply, either as a dict or an AgentNoteFrontmatter instance.
        allowed_keys: Set of frontmatter keys authorized for updates (defaults to
            SYNAPSE_PROVENANCE_KEYS).

    Returns:
        Updated markdown content with cleanly serialized frontmatter and preserved body.
    """
    if isinstance(agent_updates, AgentNoteFrontmatter):
        updates_dict = agent_updates.model_dump(exclude_unset=True)
    else:
        updates_dict = dict(agent_updates)

    existing_metadata: dict[str, Any] = {}
    body = existing_content

    if existing_content and existing_content.strip():
        try:
            post = frontmatter.loads(existing_content)
            existing_metadata = dict(post.metadata)
            body = post.content
        except Exception as exc:
            logger.warning("Failed to parse existing YAML frontmatter: %s. Recovering body.", exc)
            match = FRONTMATTER_DELIMITER_PATTERN.match(existing_content)
            if match:
                raw_fm = match.group(1)
                body = match.group(2)
                # Attempt to salvage simple key-value pairs from broken frontmatter block
                for line in raw_fm.splitlines():
                    line_str = line.strip()
                    if ":" in line_str and not line_str.startswith("#"):
                        k, _, v = line_str.partition(":")
                        k_clean = k.strip()
                        v_clean = v.strip().strip("'\"")
                        if k_clean and v_clean:
                            existing_metadata[k_clean] = v_clean
            else:
                body = existing_content

    # Apply only authorized provenance updates without corrupting user properties
    for k, v in updates_dict.items():
        if k not in allowed_keys:
            continue

        if k == "tags":
            existing_tags = normalize_tags(existing_metadata.get("tags"))
            new_tags = normalize_tags(v)
            merged_tags: list[str] = []
            seen_tags: set[str] = set()
            for t in existing_tags + new_tags:
                if t not in seen_tags:
                    seen_tags.add(t)
                    merged_tags.append(t)
            existing_metadata["tags"] = merged_tags

        elif k == "links":
            existing_links = normalize_links(existing_metadata.get("links"))
            new_links = normalize_links(v)
            merged_links: list[str] = []
            seen_links: set[str] = set()
            for lnk in existing_links + new_links:
                if lnk not in seen_links:
                    seen_links.add(lnk)
                    merged_links.append(lnk)
            existing_metadata["links"] = merged_links

        elif k == "created":
            # Preserve original creation timestamp if already present in note
            if "created" not in existing_metadata or not existing_metadata["created"]:
                existing_metadata["created"] = v

        else:
            existing_metadata[k] = v

    yaml_header = yaml.safe_dump(
        existing_metadata,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )

    body_clean = body.lstrip("\r\n")
    if body_clean:
        return f"---\n{yaml_header}---\n\n{body_clean}"
    return f"---\n{yaml_header}---\n"
