"""Core domain models for Synapse."""

from datetime import datetime
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class NoteMetadata(BaseModel):
    """Frontmatter metadata for vault notes, capturing provenance and temporal relations."""

    model_config = ConfigDict(extra="allow")

    id: str | None = None
    title: str | None = None
    created: datetime | str | None = None
    source_agent: str | None = None
    source_session: str | None = None
    status: Literal["draft", "reviewed", "superseded"] | str = "draft"
    supersedes: str | None = None
    superseded_by: str | None = None
    confidence: Literal["low", "medium", "high"] | str | None = None
    tags: list[str] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)


class MarkdownChunk(BaseModel):
    """A semantic chunk of markdown content bounded by headers or token limits."""

    id: str
    note_path: str
    chunk_index: int
    content: str
    header: str | None = None
    token_count: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None


class GraphNode(BaseModel):
    """Represents a node (note or entity) in the knowledge graph."""

    id: str
    title: str
    path: str | None = None
    mtime: float | None = None
    status: Literal["draft", "reviewed", "superseded"] | str = "draft"
    tags: list[str] = Field(default_factory=list)
    frontmatter: dict[str, Any] = Field(default_factory=dict)
    node_type: str = "note"

    @model_validator(mode="after")
    def set_default_path(self) -> Self:
        """Default path to id if not explicitly specified."""
        if self.path is None:
            self.path = self.id
        return self


class GraphEdge(BaseModel):
    """Represents a directed relationship between two nodes in the knowledge graph."""

    id: int | None = None
    source_id: str
    target_id: str
    type: Literal["wikilink", "tag", "hierarchy"] | str = "wikilink"
    weight: float = 1.0
    context_snippet: str | None = None


class IndexState(BaseModel):
    """Tracks vault indexing progress, file content hashes, and deleted tombstones."""

    last_indexed_at: datetime | None = None
    indexed_notes_count: int = 0
    indexed_chunks_count: int = 0
    indexed_edges_count: int = 0
    note_hashes: dict[str, str] = Field(default_factory=dict)
    tombstones: list[str] = Field(default_factory=list)
    status: Literal["idle", "indexing", "error"] | str = "idle"
    error_message: str | None = None

    def add_tombstone(self, note_path: str) -> None:
        """Record a deleted note path for index cleanup."""
        if note_path not in self.tombstones:
            self.tombstones.append(note_path)
        self.note_hashes.pop(note_path, None)

    def remove_tombstone(self, note_path: str) -> None:
        """Remove a note path from tombstones after cleanup."""
        if note_path in self.tombstones:
            self.tombstones.remove(note_path)

    def update_note_hash(self, note_path: str, hash_val: str) -> None:
        """Update the stored content hash for a note."""
        self.note_hashes[note_path] = hash_val
        self.remove_tombstone(note_path)
