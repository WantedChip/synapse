"""Frontmatter parsing and metadata normalization for Obsidian markdown notes."""

from __future__ import annotations

import logging
import re
from typing import Any

import frontmatter

from synapse.models import NoteMetadata

logger = logging.getLogger(__name__)

# Regex pattern matching YAML frontmatter delimited by --- or ...
FRONTMATTER_DELIMITER_PATTERN = re.compile(
    r"^---\s*\r?\n(.*?)\r?\n(?:---|\.\.\.)\s*\r?\n?(.*)$",
    re.DOTALL,
)

# Regex to detect wikilinks like [[Target]] or [[Target|Alias]]
WIKILINK_PATTERN = re.compile(r"\[\[(.*?)\]\]")


def normalize_tags(raw_tags: Any) -> list[str]:
    """Normalize frontmatter tags into a deduplicated list of clean tag strings without '#'."""
    if raw_tags is None:
        return []

    tags: list[str] = []
    if isinstance(raw_tags, (list, tuple, set)):
        items = list(raw_tags)
    elif isinstance(raw_tags, str):
        # Handle comma-separated or space-separated tags
        raw_str = raw_tags.strip()
        if not raw_str:
            return []
        if "," in raw_str:
            items = [item.strip() for item in raw_str.split(",") if item.strip()]
        elif " " in raw_str and "#" in raw_str:
            items = [item.strip() for item in raw_str.split() if item.strip()]
        else:
            items = [raw_str]
    else:
        items = [str(raw_tags)]

    seen: set[str] = set()
    for item in items:
        clean = str(item).strip()
        if clean.startswith("#"):
            clean = clean[1:].strip()
        if clean and clean not in seen:
            seen.add(clean)
            tags.append(clean)

    return tags


def normalize_links(raw_links: Any) -> list[str]:
    """Normalize frontmatter links into a deduplicated list of string targets or wikilinks."""
    if raw_links is None:
        return []

    links: list[str] = []
    if isinstance(raw_links, (list, tuple, set)):
        items = list(raw_links)
    elif isinstance(raw_links, str):
        raw_str = raw_links.strip()
        if not raw_str:
            return []
        # If contains wikilinks, extract them all
        wikilinks = WIKILINK_PATTERN.findall(raw_str)
        if wikilinks:
            items = [f"[[{wl}]]" for wl in wikilinks]
        elif "," in raw_str:
            items = [item.strip() for item in raw_str.split(",") if item.strip()]
        else:
            items = [raw_str]
    else:
        items = [str(raw_links)]

    seen: set[str] = set()
    for item in items:
        clean = str(item).strip()
        if clean and clean not in seen:
            seen.add(clean)
            links.append(clean)

    return links


def normalize_aliases(raw_aliases: Any) -> list[str]:
    """Normalize frontmatter aliases into a deduplicated list of string aliases."""
    if raw_aliases is None:
        return []

    aliases: list[str] = []
    if isinstance(raw_aliases, (list, tuple, set)):
        items = list(raw_aliases)
    elif isinstance(raw_aliases, str):
        raw_str = raw_aliases.strip()
        if not raw_str:
            return []
        if "," in raw_str:
            items = [item.strip() for item in raw_str.split(",") if item.strip()]
        else:
            items = [raw_str]
    else:
        items = [str(raw_aliases)]

    seen: set[str] = set()
    for item in items:
        clean = str(item).strip()
        if clean and clean not in seen:
            seen.add(clean)
            aliases.append(clean)

    return aliases


def normalize_status(raw_status: Any) -> str:
    """Normalize note status, defaulting to 'draft'."""
    if raw_status is None:
        return "draft"
    status_str = str(raw_status).strip()
    if not status_str:
        return "draft"
    lower_status = status_str.lower()
    if lower_status in ("draft", "reviewed", "superseded"):
        return lower_status
    return status_str


def normalize_metadata(raw_dict: dict[str, Any]) -> NoteMetadata:
    """Normalize raw dictionary keys and values into a NoteMetadata domain instance."""
    data = dict(raw_dict)

    # Normalize tags (check 'tags' then 'tag')
    raw_tags = data.pop("tags", None)
    if raw_tags is None:
        raw_tags = data.pop("tag", None)
    data["tags"] = normalize_tags(raw_tags)

    # Normalize links (check 'links' then 'link')
    raw_links = data.pop("links", None)
    if raw_links is None:
        raw_links = data.pop("link", None)
    data["links"] = normalize_links(raw_links)

    # Normalize aliases (check 'aliases' then 'alias')
    raw_aliases = data.pop("aliases", None)
    if raw_aliases is None:
        raw_aliases = data.pop("alias", None)
    data["aliases"] = normalize_aliases(raw_aliases)

    # Normalize status
    raw_status = data.get("status")
    data["status"] = normalize_status(raw_status)

    return NoteMetadata.model_validate(data)


def parse_frontmatter(content: str) -> tuple[NoteMetadata, str]:
    """Parse YAML frontmatter from markdown content and isolate raw markdown body.

    Handles valid YAML metadata as well as malformed frontmatter gracefully.
    Returns a tuple of (NoteMetadata, raw_markdown_body).
    """
    if not content or not content.strip():
        return NoteMetadata(), content

    try:
        post = frontmatter.loads(content)
        metadata = normalize_metadata(post.metadata)
        body = post.content
        return metadata, body
    except Exception as exc:
        logger.warning("Failed to parse YAML frontmatter: %s. Attempting fallback.", exc)
        # Attempt to isolate body by stripping malformed frontmatter delimited by ---
        match = FRONTMATTER_DELIMITER_PATTERN.match(content)
        if match:
            # Frontmatter block existed but had invalid YAML syntax
            body = match.group(2)
            # Create a default metadata object with status='draft'
            metadata = NoteMetadata()
            return metadata, body

        # No delimiter found, treat entire content as raw markdown body
        return NoteMetadata(), content


extract_frontmatter = parse_frontmatter
