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
    superseded_by: str | None = None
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
    type: Literal["wikilink", "tag", "hierarchy", "supersedes"] | str = "wikilink"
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


class Subgraph(BaseModel):
    """A topological subgraph of interconnected notes and directed edges."""

    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    seed_notes: list[str] = Field(default_factory=list)
    max_depth: int = 2

    @property
    def node_ids(self) -> set[str]:
        """Set of all node identifiers in this subgraph."""
        return {n.id for n in self.nodes}

    @property
    def node_map(self) -> dict[str, GraphNode]:
        """Mapping of node IDs to GraphNode instances."""
        return {n.id: n for n in self.nodes}

    def get_node(self, node_id: str) -> GraphNode | None:
        """Retrieve a node by identifier if present in the subgraph."""
        for n in self.nodes:
            if n.id == node_id:
                return n
        return None

    def get_outgoing_edges(self, node_id: str) -> list[GraphEdge]:
        """Retrieve all outgoing directed edges originating from node_id."""
        return [e for e in self.edges if e.source_id == node_id]

    def get_incoming_edges(self, node_id: str) -> list[GraphEdge]:
        """Retrieve all incoming directed backlinks pointing to node_id."""
        return [e for e in self.edges if e.target_id == node_id]

    def get_connections(self, node_id: str) -> dict[str, list[GraphEdge]]:
        """Return adjacent edge connections partitioned by directionality."""
        return {
            "outgoing": self.get_outgoing_edges(node_id),
            "incoming": self.get_incoming_edges(node_id),
        }

    def get_adjacent_node_ids(self, node_id: str, direction: str = "both") -> set[str]:
        """Return set of adjacent node IDs based on direction ('both', 'outgoing', 'incoming')."""
        adj: set[str] = set()
        if direction in ("outgoing", "both"):
            adj.update(e.target_id for e in self.edges if e.source_id == node_id)
        if direction in ("incoming", "both"):
            adj.update(e.source_id for e in self.edges if e.target_id == node_id)
        return adj

    def get_neighbors(self, node_id: str, direction: str = "both") -> list[GraphNode]:
        """Return adjacent GraphNode instances based on direction."""
        adj_ids = self.get_adjacent_node_ids(node_id, direction=direction)
        return [n for n in self.nodes if n.id in adj_ids]
