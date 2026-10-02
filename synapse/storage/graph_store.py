"""SQLite relational graph store for notes, wikilinks, tags, and topological connections."""

from __future__ import annotations

import functools
import json
import logging
import sqlite3
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar, cast

from synapse.models import GraphEdge, GraphNode

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def _synchronized(func: F) -> F:
    """Decorator ensuring method execution is serialized by the instance's reentrant lock."""

    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return func(self, *args, **kwargs)

    return cast(F, wrapper)


def _normalize_path(path: str) -> str:
    """Normalize a note path by converting backslashes to forward slashes and stripping slashes."""
    return path.replace("\\", "/").strip("./")


class SQLiteGraphStore:
    """
    SQLite relational graph store for note nodes and relational edges.

    Stores note metadata in the `nodes` table and directed relationships
    (wikilinks, tags, backlinks) in the `edges` table with high-performance
    indices for traversal.
    """

    def __init__(
        self,
        database_dir: str | Path | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        """
        Initialize the SQLite graph store.

        Args:
            database_dir: Directory where graph.db should be created (defaults to ~/.synapse).
            db_path: Direct path to SQLite database or ':memory:'.
                Takes precedence over database_dir.
        """
        self._lock = threading.RLock()
        if db_path is not None:
            if str(db_path) == ":memory:":
                self.db_path: Path | str = ":memory:"
            else:
                self.db_path = Path(db_path).expanduser().resolve()
        elif database_dir is not None:
            resolved_dir = Path(database_dir).expanduser().resolve()
            if resolved_dir.suffix in (".db", ".sqlite", ".sqlite3"):
                self.db_path = resolved_dir
            else:
                self.db_path = resolved_dir / "graph.db"
        else:
            self.db_path = (Path.home() / ".synapse" / "graph.db").resolve()

        if isinstance(self.db_path, Path):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            self.conn.execute("PRAGMA journal_mode = WAL;")
            self.conn.execute("PRAGMA busy_timeout = 30000;")
        else:
            self.conn = sqlite3.connect(":memory:", timeout=30.0, check_same_thread=False)
            self.conn.execute("PRAGMA busy_timeout = 30000;")

        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA synchronous = NORMAL;")
        self.conn.execute(
            "PRAGMA foreign_keys = OFF;"
        )  # Allow unresolved/dangling wikilink targets
        self._init_tables()

    @property
    def lock(self) -> threading.RLock:
        """Return the reentrant synchronization lock for this graph store."""
        return self._lock

    @_synchronized
    def _init_tables(self) -> None:
        """Create nodes and edges tables and indices if they do not exist."""
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    mtime REAL DEFAULT 0.0,
                    status TEXT DEFAULT 'draft',
                    superseded_by TEXT,
                    frontmatter_json TEXT DEFAULT '{}'
                );
                """
            )
            try:
                self.conn.execute("ALTER TABLE nodes ADD COLUMN superseded_by TEXT;")
            except sqlite3.OperationalError:
                pass
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    weight REAL DEFAULT 1.0,
                    context_snippet TEXT
                );
                """
            )
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(type);")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_status ON nodes(status);")
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_nodes_superseded_by ON nodes(superseded_by);"
            )

    @_synchronized
    def sync_note_graph(
        self,
        note_path: str,
        title: str | None = None,
        mtime: float | None = 0.0,
        status: str = "draft",
        superseded_by: str | None = None,
        frontmatter: dict[str, Any] | None = None,
        links: Sequence[Any] | None = None,
        tags: Sequence[str] | None = None,
    ) -> None:
        """
        Atomically synchronize a note and its outgoing edges in the graph store.

        Upserts node metadata, purges all prior outgoing edges for this note, and
        inserts current links and tag relationships.

        Args:
            note_path: Relative note path in vault (used as node ID).
            title: Human-readable note title. Defaults to stem of note_path.
            mtime: File modification timestamp.
            status: Lifecycle status ('draft', 'reviewed', 'superseded').
            superseded_by: Optional ID/path of newer note superseding this note.
            frontmatter: Dictionary of frontmatter properties.
            links: Collection of outgoing links (GraphEdge, dicts, tuples, or ResolvedLinks).
            tags: Collection of tag strings associated with this note.
        """
        norm_note_path = _normalize_path(note_path)
        resolved_title = title if title and title.strip() else Path(norm_note_path).stem
        resolved_mtime = float(mtime) if mtime is not None else 0.0
        resolved_status = status or "draft"

        fm_dict = dict(frontmatter) if frontmatter is not None else {}
        if tags is not None and "tags" not in fm_dict:
            fm_dict["tags"] = list(tags)

        if superseded_by is None and "superseded_by" in fm_dict and fm_dict["superseded_by"]:
            superseded_by = str(fm_dict["superseded_by"])

        # Check existing node in DB for preserved superseded_by
        if superseded_by is None:
            cur = self.conn.execute(
                "SELECT superseded_by, status FROM nodes WHERE id = ?;", (norm_note_path,)
            )
            ex_row = cur.fetchone()
            if ex_row and ex_row["superseded_by"]:
                superseded_by = str(ex_row["superseded_by"])

        # Check incoming 'supersedes' edge
        if superseded_by is None:
            cur = self.conn.execute(
                "SELECT source_id FROM edges WHERE target_id = ? AND type = 'supersedes' LIMIT 1;",
                (norm_note_path,),
            )
            edge_row = cur.fetchone()
            if edge_row and edge_row["source_id"]:
                superseded_by = str(edge_row["source_id"])

        if superseded_by:
            resolved_status = "superseded"
            fm_dict["superseded_by"] = superseded_by

        fm_dict["status"] = resolved_status
        frontmatter_json = json.dumps(fm_dict)

        # Prepare edge records
        edge_records: list[tuple[str, str, str, float, str | None]] = []
        seen_edges: set[tuple[str, str, str]] = set()

        if links:
            for item in links:
                target_id = ""
                edge_type = "wikilink"
                weight = 1.0
                snippet: str | None = None

                if isinstance(item, str):
                    target_id = item
                elif isinstance(item, GraphEdge):
                    target_id = item.target_id
                    edge_type = item.type
                    weight = item.weight
                    snippet = item.context_snippet
                elif isinstance(item, dict):
                    target_id = str(
                        item.get("target_id", item.get("target_path", item.get("target", "")))
                    )
                    edge_type = str(item.get("type", "wikilink"))
                    weight = float(item.get("weight", 1.0))
                    snippet = item.get("context_snippet")
                elif isinstance(item, (tuple, list)):
                    target_id = str(item[0])
                    snippet = str(item[1]) if len(item) > 1 and item[1] is not None else None
                    edge_type = str(item[2]) if len(item) > 2 else "wikilink"
                    weight = float(item[3]) if len(item) > 3 else 1.0
                elif hasattr(item, "target_path"):  # ResolvedLink
                    target_id = item.target_path
                    snippet = getattr(item, "context_snippet", None)
                    edge_type = "wikilink"
                    weight = 1.0
                elif hasattr(item, "target"):  # WikilinkMatch
                    target_id = item.target
                    snippet = getattr(item, "context_snippet", None)
                    edge_type = "wikilink"
                    weight = 1.0

                target_id = _normalize_path(target_id)
                if not target_id:
                    continue

                edge_key = (norm_note_path, target_id, edge_type)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    edge_records.append((norm_note_path, target_id, edge_type, weight, snippet))

        if tags:
            for raw_tag in tags:
                tag_str = str(raw_tag).strip()
                if not tag_str:
                    continue
                tag_target = tag_str if tag_str.startswith("#") else f"#{tag_str}"
                edge_key = (norm_note_path, tag_target, "tag")
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    edge_records.append((norm_note_path, tag_target, "tag", 1.0, None))

        with self.conn:
            # 1. Upsert node in nodes table
            self.conn.execute(
                """
                INSERT INTO nodes (id, title, mtime, status, superseded_by, frontmatter_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    mtime = excluded.mtime,
                    status = excluded.status,
                    superseded_by = excluded.superseded_by,
                    frontmatter_json = excluded.frontmatter_json;
                """,
                (
                    norm_note_path,
                    resolved_title,
                    resolved_mtime,
                    resolved_status,
                    superseded_by,
                    frontmatter_json,
                ),
            )

            # 2. Cleanly purge prior outgoing edges for this note
            self.conn.execute("DELETE FROM edges WHERE source_id = ?;", (norm_note_path,))

            # 3. Insert current refreshed edges
            if edge_records:
                self.conn.executemany(
                    """
                    INSERT INTO edges (source_id, target_id, type, weight, context_snippet)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    edge_records,
                )

    @_synchronized
    def remove_note_graph(self, note_path: str) -> None:
        """
        Delete a note node and all its connected incoming and outgoing edges.

        Args:
            note_path: Relative note path in vault.
        """
        norm_path = _normalize_path(note_path)
        with self.conn:
            self.conn.execute("DELETE FROM nodes WHERE id = ?;", (norm_path,))
            self.conn.execute(
                "DELETE FROM edges WHERE source_id = ? OR target_id = ?;",
                (norm_path, norm_path),
            )

    @_synchronized
    def _row_to_node(self, row: sqlite3.Row) -> GraphNode:
        """Convert a SQLite nodes row into a typed GraphNode domain model."""
        try:
            frontmatter = json.loads(row["frontmatter_json"]) if row["frontmatter_json"] else {}
        except Exception:
            frontmatter = {}

        superseded_by: str | None = None
        if "superseded_by" in row.keys() and row["superseded_by"]:
            superseded_by = str(row["superseded_by"])
        elif frontmatter.get("superseded_by"):
            superseded_by = str(frontmatter["superseded_by"])

        tag_cursor = self.conn.execute(
            """
            SELECT target_id FROM edges
            WHERE source_id = ? AND type = 'tag'
            ORDER BY target_id ASC;
            """,
            (row["id"],),
        )
        edge_tags = [t_row["target_id"].lstrip("#") for t_row in tag_cursor.fetchall()]
        fm_tags = (
            list(frontmatter.get("tags", []))
            if isinstance(frontmatter.get("tags"), (list, tuple))
            else []
        )
        seen_tags: set[str] = set()
        tags: list[str] = []
        for t in fm_tags + edge_tags:
            t_clean = str(t).lstrip("#")
            if t_clean and t_clean not in seen_tags:
                seen_tags.add(t_clean)
                tags.append(t_clean)

        return GraphNode(
            id=row["id"],
            title=row["title"],
            path=row["id"],
            mtime=row["mtime"],
            status=row["status"],
            superseded_by=superseded_by,
            tags=tags,
            frontmatter=frontmatter,
            node_type="note",
        )

    @_synchronized
    def get_node(self, note_path: str) -> GraphNode | None:
        """Retrieve a single note node by relative path or return None if not indexed."""
        norm_path = _normalize_path(note_path)
        cursor = self.conn.execute(
            "SELECT id, title, mtime, status, superseded_by, frontmatter_json "
            "FROM nodes WHERE id = ?;",
            (norm_path,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_node(row)

    @_synchronized
    def list_nodes(
        self,
        status: str | None = None,
        limit: int | None = None,
    ) -> list[GraphNode]:
        """
        List indexed nodes with optional status filtering and limit.

        Args:
            status: Optional lifecycle status filter ('draft', 'reviewed', etc.).
            limit: Maximum number of nodes to return.
        """
        query = "SELECT id, title, mtime, status, superseded_by, frontmatter_json FROM nodes"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY id ASC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        cursor = self.conn.execute(query, params)
        return [self._row_to_node(row) for row in cursor.fetchall()]

    @_synchronized
    def mark_superseded(
        self,
        target_path_or_id: str,
        superseded_by_id: str,
    ) -> bool:
        """
        Update an earlier note's metadata in SQLite nodes table.

        Sets status='superseded' and populates superseded_by=<superseded_by_id>,
        and updates frontmatter_json.

        Args:
            target_path_or_id: Target note path or identifier to supersede.
            superseded_by_id: Identifier or path of the superseding note.

        Returns:
            True if the target note was found and marked or inserted as placeholder.
        """
        norm_target = _normalize_path(target_path_or_id)
        with self.conn:
            cursor = self.conn.execute(
                """
                SELECT id, title, mtime, frontmatter_json
                FROM nodes
                WHERE id = ?
                   OR id = ?
                   OR id = ?
                   OR json_extract(frontmatter_json, '$.id') = ?
                LIMIT 1;
                """,
                (
                    norm_target,
                    f"{norm_target}.md" if not norm_target.endswith(".md") else norm_target,
                    norm_target[:-3] if norm_target.endswith(".md") else norm_target,
                    target_path_or_id,
                ),
            )
            row = cursor.fetchone()
            if row:
                node_id = row["id"]
                try:
                    fm = json.loads(row["frontmatter_json"]) if row["frontmatter_json"] else {}
                except Exception:
                    fm = {}
                fm["status"] = "superseded"
                fm["superseded_by"] = superseded_by_id
                fm_json = json.dumps(fm)

                self.conn.execute(
                    """
                    UPDATE nodes
                    SET status = 'superseded',
                        superseded_by = ?,
                        frontmatter_json = ?
                    WHERE id = ?;
                    """,
                    (superseded_by_id, fm_json, node_id),
                )
                return True
            else:
                target_path = norm_target if norm_target.endswith(".md") else f"{norm_target}.md"
                title = Path(target_path).stem
                fm = {
                    "id": target_path_or_id,
                    "status": "superseded",
                    "superseded_by": superseded_by_id,
                }
                self.conn.execute(
                    """
                    INSERT INTO nodes (id, title, mtime, status, superseded_by, frontmatter_json)
                    VALUES (?, ?, 0.0, 'superseded', ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        status = 'superseded',
                        superseded_by = excluded.superseded_by,
                        frontmatter_json = excluded.frontmatter_json;
                    """,
                    (target_path, title, superseded_by_id, json.dumps(fm)),
                )
                return True

    @_synchronized
    def get_superseded_notes(self, note_path_or_id: str) -> list[GraphNode]:
        """Retrieve notes that the specified note supersedes via outgoing 'supersedes' edges."""
        norm_path = _normalize_path(note_path_or_id)
        cursor = self.conn.execute(
            """
            SELECT n.id, n.title, n.mtime, n.status, n.superseded_by, n.frontmatter_json
            FROM nodes n
            JOIN edges e ON n.id = e.target_id
            WHERE e.source_id = ? AND e.type = 'supersedes'
            ORDER BY n.id ASC;
            """,
            (norm_path,),
        )
        return [self._row_to_node(row) for row in cursor.fetchall()]

    @_synchronized
    def get_superseding_note(self, note_path_or_id: str) -> GraphNode | None:
        """Retrieve the note that supersedes the specified note."""
        norm_path = _normalize_path(note_path_or_id)
        cursor = self.conn.execute(
            """
            SELECT n.id, n.title, n.mtime, n.status, n.superseded_by, n.frontmatter_json
            FROM nodes n
            JOIN edges e ON n.id = e.source_id
            WHERE e.target_id = ? AND e.type = 'supersedes'
            LIMIT 1;
            """,
            (norm_path,),
        )
        row = cursor.fetchone()
        if row:
            return self._row_to_node(row)

        # Fallback to checking superseded_by column
        node = self.get_node(norm_path)
        if node and node.superseded_by:
            return self.get_node(node.superseded_by)
        return None

    @_synchronized
    def get_supersession_lineage(self, note_path_or_id: str) -> list[GraphNode]:
        """
        Traverse the full supersession lineage chain from oldest ancestor to newest revision.
        """
        norm_path = _normalize_path(note_path_or_id)
        current = self.get_node(norm_path)
        if not current:
            return []

        # 1. Traverse backwards to find the root / oldest ancestor
        root = current
        visited_backward: set[str] = {root.id}
        while True:
            cursor = self.conn.execute(
                """
                SELECT target_id FROM edges
                WHERE source_id = ? AND type = 'supersedes'
                LIMIT 1;
                """,
                (root.id,),
            )
            row = cursor.fetchone()
            if not row:
                break
            prev_id = str(row["target_id"])
            if prev_id in visited_backward:
                break
            prev_node = self.get_node(prev_id)
            if not prev_node:
                break
            visited_backward.add(prev_id)
            root = prev_node

        # 2. Traverse forward from root to tip
        lineage: list[GraphNode] = [root]
        visited_forward: set[str] = {root.id}
        curr = root
        while True:
            next_node = self.get_superseding_note(curr.id)
            if not next_node or next_node.id in visited_forward:
                break
            visited_forward.add(next_node.id)
            lineage.append(next_node)
            curr = next_node

        return lineage

    @_synchronized
    def count_nodes(self) -> int:
        """Return total number of indexed note nodes."""
        cursor = self.conn.execute("SELECT COUNT(*) AS c FROM nodes;")
        row = cursor.fetchone()
        return int(row["c"]) if row else 0

    @_synchronized
    def count_edges(self, edge_type: str | None = None) -> int:
        """Return total number of graph edges, optionally filtered by edge type."""
        if edge_type is not None:
            cursor = self.conn.execute(
                "SELECT COUNT(*) AS c FROM edges WHERE type = ?;", (edge_type,)
            )
        else:
            cursor = self.conn.execute("SELECT COUNT(*) AS c FROM edges;")
        row = cursor.fetchone()
        return int(row["c"]) if row else 0

    @_synchronized
    def get_outgoing_links(
        self,
        note_path: str,
        edge_type: str | None = None,
    ) -> list[GraphEdge]:
        """
        Retrieve all outgoing links originating from a note.

        Args:
            note_path: Source note path.
            edge_type: Optional edge type filter ('wikilink', 'tag', etc.).
        """
        norm_path = _normalize_path(note_path)
        if edge_type is not None:
            cursor = self.conn.execute(
                """
                SELECT id, source_id, target_id, type, weight, context_snippet
                FROM edges
                WHERE source_id = ? AND type = ?
                ORDER BY id ASC;
                """,
                (norm_path, edge_type),
            )
        else:
            cursor = self.conn.execute(
                """
                SELECT id, source_id, target_id, type, weight, context_snippet
                FROM edges
                WHERE source_id = ?
                ORDER BY id ASC;
                """,
                (norm_path,),
            )
        return [
            GraphEdge(
                id=row["id"],
                source_id=row["source_id"],
                target_id=row["target_id"],
                type=row["type"],
                weight=row["weight"],
                context_snippet=row["context_snippet"],
            )
            for row in cursor.fetchall()
        ]

    @_synchronized
    def get_incoming_backlinks(
        self,
        note_path: str,
        edge_type: str | None = None,
    ) -> list[GraphEdge]:
        """
        Retrieve all incoming backlinks pointing to a note.

        Args:
            note_path: Target note path.
            edge_type: Optional edge type filter ('wikilink', 'tag', etc.).
        """
        norm_path = _normalize_path(note_path)
        if edge_type is not None:
            cursor = self.conn.execute(
                """
                SELECT id, source_id, target_id, type, weight, context_snippet
                FROM edges
                WHERE target_id = ? AND type = ?
                ORDER BY id ASC;
                """,
                (norm_path, edge_type),
            )
        else:
            cursor = self.conn.execute(
                """
                SELECT id, source_id, target_id, type, weight, context_snippet
                FROM edges
                WHERE target_id = ?
                ORDER BY id ASC;
                """,
                (norm_path,),
            )
        return [
            GraphEdge(
                id=row["id"],
                source_id=row["source_id"],
                target_id=row["target_id"],
                type=row["type"],
                weight=row["weight"],
                context_snippet=row["context_snippet"],
            )
            for row in cursor.fetchall()
        ]

    @_synchronized
    def get_adjacent_nodes(
        self,
        note_path: str,
        depth: int = 1,
        include_unresolved: bool = False,
        direction: str = "both",
    ) -> list[GraphNode]:
        """
        Perform breadth-first graph traversal up to specified depth to find adjacent notes.

        Args:
            note_path: Origin note path.
            depth: Number of graph hops (default: 1).
            include_unresolved: If True, returns stub GraphNode instances for unresolved targets.
            direction: Traversal direction ('both', 'outgoing', or 'incoming').
        """
        norm_path = _normalize_path(note_path)
        if depth < 1:
            return []

        visited: set[str] = {norm_path}
        current_frontier: set[str] = {norm_path}

        for _ in range(depth):
            if not current_frontier:
                break

            next_frontier: set[str] = set()
            placeholders = ",".join("?" for _ in current_frontier)
            frontier_list = list(current_frontier)

            if direction == "outgoing":
                sql = (
                    f"SELECT DISTINCT target_id AS neighbor FROM edges "
                    f"WHERE source_id IN ({placeholders}) AND type = 'wikilink';"
                )
                params: list[Any] = frontier_list
            elif direction == "incoming":
                sql = (
                    f"SELECT DISTINCT source_id AS neighbor FROM edges "
                    f"WHERE target_id IN ({placeholders}) AND type = 'wikilink';"
                )
                params = frontier_list
            else:  # "both"
                sql = (
                    f"SELECT DISTINCT target_id AS neighbor FROM edges "
                    f"WHERE source_id IN ({placeholders}) AND type = 'wikilink' "
                    f"UNION "
                    f"SELECT DISTINCT source_id AS neighbor FROM edges "
                    f"WHERE target_id IN ({placeholders}) AND type = 'wikilink';"
                )
                params = frontier_list + frontier_list

            cursor = self.conn.execute(sql, params)
            for row in cursor.fetchall():
                neighbor = str(row["neighbor"])
                # Exclude tag targets and already visited nodes
                if not neighbor.startswith("#") and neighbor not in visited:
                    next_frontier.add(neighbor)
                    visited.add(neighbor)

            current_frontier = next_frontier

        adjacent_ids = list(visited - {norm_path})
        if not adjacent_ids:
            return []

        placeholders = ",".join("?" for _ in adjacent_ids)
        cursor = self.conn.execute(
            f"""
            SELECT id, title, mtime, status, superseded_by, frontmatter_json
            FROM nodes WHERE id IN ({placeholders});
            """,
            adjacent_ids,
        )

        nodes: list[GraphNode] = []
        found_ids: set[str] = set()
        for row in cursor.fetchall():
            found_ids.add(row["id"])
            nodes.append(self._row_to_node(row))

        if include_unresolved:
            for aid in adjacent_ids:
                if aid not in found_ids:
                    nodes.append(
                        GraphNode(
                            id=aid,
                            title=Path(aid).stem,
                            path=aid,
                            status="draft",
                            node_type="unresolved",
                        )
                    )

        nodes.sort(key=lambda n: n.id)
        return nodes

    @_synchronized
    def get_all_edges(
        self,
        edge_type: str | None = None,
        limit: int | None = None,
    ) -> list[GraphEdge]:
        """
        Retrieve all graph edges.

        Args:
            edge_type: Optional edge type filter ('wikilink', 'tag', etc.).
            limit: Maximum number of edges to return.
        """
        query = "SELECT id, source_id, target_id, type, weight, context_snippet FROM edges"
        params: list[Any] = []
        if edge_type is not None:
            query += " WHERE type = ?"
            params.append(edge_type)
        query += " ORDER BY id ASC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        cursor = self.conn.execute(query, params)
        return [
            GraphEdge(
                id=row["id"],
                source_id=row["source_id"],
                target_id=row["target_id"],
                type=row["type"],
                weight=row["weight"],
                context_snippet=row["context_snippet"],
            )
            for row in cursor.fetchall()
        ]

    @_synchronized
    def get_unresolved_links(self) -> list[str]:
        """Return distinct target paths of wikilinks that do not exist as indexed nodes."""
        cursor = self.conn.execute(
            """
            SELECT DISTINCT e.target_id
            FROM edges e
            LEFT JOIN nodes n ON e.target_id = n.id
            WHERE e.type = 'wikilink' AND n.id IS NULL
            ORDER BY e.target_id ASC;
            """
        )
        return [row["target_id"] for row in cursor.fetchall()]

    @_synchronized
    def get_notes_for_tag(self, tag: str) -> list[GraphNode]:
        """Retrieve all note nodes linked to a specific tag."""
        clean_tag = tag.strip().lstrip("#")
        tag_with_hash = f"#{clean_tag}"
        cursor = self.conn.execute(
            """
            SELECT DISTINCT n.id, n.title, n.mtime, n.status, n.superseded_by, n.frontmatter_json
            FROM nodes n
            JOIN edges e ON n.id = e.source_id
            WHERE e.type = 'tag' AND (e.target_id = ? OR e.target_id = ?)
            ORDER BY n.id ASC;
            """,
            (tag_with_hash, clean_tag),
        )
        return [self._row_to_node(row) for row in cursor.fetchall()]

    @_synchronized
    def get_all_tags(self) -> list[str]:
        """Retrieve a deduplicated list of all distinct tags across the graph."""
        cursor = self.conn.execute(
            """
            SELECT DISTINCT target_id
            FROM edges
            WHERE type = 'tag'
            ORDER BY target_id ASC;
            """
        )
        return [row["target_id"].lstrip("#") for row in cursor.fetchall()]

    @_synchronized
    def clear(self) -> None:
        """Purge all nodes and edges from the store."""
        with self.conn:
            self.conn.execute("DELETE FROM edges;")
            self.conn.execute("DELETE FROM nodes;")

    @_synchronized
    def close(self) -> None:
        """Close the SQLite database connection."""
        self.conn.close()

    def __enter__(self) -> SQLiteGraphStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


# Canonical alias
GraphStore = SQLiteGraphStore
