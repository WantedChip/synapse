"""Pydantic schemas and generators for agent note frontmatter."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def slugify(text: str) -> str:
    """Convert human-readable note title into an Obsidian-safe hyphenated slug."""
    s = text.lower().strip()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"[\s_]+", "-", s)
    s = re.sub(r"-+", "-", s)
    s = s.strip("-")
    return s or "note"


def generate_note_id(title: str, now: datetime | None = None) -> str:
    """Generate a unique note identifier in YYYY-MM-DD-HHMM-slug format.

    Uses local timezone by default.
    """
    dt = now if now is not None else datetime.now().astimezone()
    if dt.tzinfo is None:
        dt = dt.astimezone()
    prefix = dt.strftime("%Y-%m-%d-%H%M")
    slug = slugify(title)
    return f"{prefix}-{slug}"


def default_created_timestamp(dt: datetime | None = None) -> str:
    """Generate an ISO 8601 timestamp with local timezone offset."""
    target = dt if dt is not None else datetime.now().astimezone()
    if target.tzinfo is None:
        target = target.astimezone()
    return target.isoformat(timespec="seconds")


class AgentNoteFrontmatter(BaseModel):
    """Pydantic schema for agent-authored frontmatter in Obsidian markdown notes.

    Captures provenance, local timestamps, confidence ratings, and temporal graph links.
    Configured with extra='allow' to preserve arbitrary user/Dataview attributes.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    created: str = Field(default_factory=default_created_timestamp)
    source_agent: str
    source_session: str
    status: Literal["draft", "reviewed", "superseded"] = "draft"
    supersedes: str | None = None
    superseded_by: str | None = None
    confidence: Literal["low", "medium", "high"] = "medium"
    tags: list[str] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)
    title: str | None = None

    @field_validator("created", mode="before")
    @classmethod
    def validate_created(cls, v: Any) -> str:
        """Ensure created timestamp is serialized as an ISO 8601 string with timezone offset."""
        if v is None:
            return default_created_timestamp()
        if isinstance(v, datetime):
            dt = v if v.tzinfo is not None else v.astimezone()
            return dt.isoformat(timespec="seconds")
        if isinstance(v, str):
            v_str = v.strip()
            if not v_str:
                return default_created_timestamp()
            return v_str
        return str(v)

    @field_validator("tags", mode="before")
    @classmethod
    def validate_tags(cls, v: Any) -> list[str]:
        """Normalize tags into a deduplicated list of clean string tags without '#'."""
        if v is None:
            return []
        if isinstance(v, str):
            v_str = v.strip()
            if not v_str:
                return []
            if "," in v_str:
                items = [item.strip() for item in v_str.split(",") if item.strip()]
            else:
                items = [item.strip() for item in v_str.split() if item.strip()]
        elif isinstance(v, (list, tuple, set)):
            items = list(v)
        else:
            items = [str(v)]

        result: list[str] = []
        seen: set[str] = set()
        for item in items:
            clean = str(item).strip()
            while clean.startswith("#"):
                clean = clean[1:].strip()
            if clean and clean not in seen:
                seen.add(clean)
                result.append(clean)
        return result

    @field_validator("links", mode="before")
    @classmethod
    def validate_links(cls, v: Any) -> list[str]:
        """Normalize links into a deduplicated list of wikilink strings or target names."""
        if v is None:
            return []
        if isinstance(v, str):
            v_str = v.strip()
            if not v_str:
                return []
            wikilinks = re.findall(r"\[\[(.*?)\]\]", v_str)
            if wikilinks:
                items = [f"[[{wl}]]" for wl in wikilinks]
            elif "," in v_str:
                items = [item.strip() for item in v_str.split(",") if item.strip()]
            else:
                items = [v_str]
        elif isinstance(v, (list, tuple, set)):
            items = list(v)
        else:
            items = [str(v)]

        result: list[str] = []
        seen: set[str] = set()
        for item in items:
            clean = str(item).strip()
            if clean and clean not in seen:
                seen.add(clean)
                result.append(clean)
        return result
