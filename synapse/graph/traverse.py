"""Topological graph traversal, k-hop subgraph expansion, and structural centrality utilities."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from synapse.models import GraphEdge, GraphNode, Subgraph
from synapse.storage.graph_store import SQLiteGraphStore, _normalize_path

logger = logging.getLogger(__name__)


def expand_subgraph(
    graph_store: SQLiteGraphStore,
    seed_notes: Sequence[str] | str,
    max_depth: int = 2,
    direction: str = "both",
    include_unresolved: bool = False,
    edge_types: Sequence[str] | None = ("wikilink",),
) -> Subgraph:
    """
    Expand a topological subgraph from one or more seed notes up to a maximum hop depth.

    Queries the SQLite `edges` and `nodes` tables to discover connected notes and their
    directional relationships (outgoing wikilinks and incoming backlinks). Employs a
    visited set and depth counter to protect against cyclic traversals.

    Args:
        graph_store: SQLiteGraphStore instance holding vault nodes and edges.
        seed_notes: One or more relative note paths acting as traversal origin(s).
        max_depth: Maximum number of hops from seed notes (default: 2).
        direction: Traversal direction ('both', 'outgoing', or 'incoming').
        include_unresolved: If True, generate stub GraphNode models for dangling wikilinks.
        edge_types: Allowed edge types to follow (defaults to ('wikilink',); None follows all).

    Returns:
        A typed Subgraph containing discovered GraphNode and GraphEdge instances.
    """
    if isinstance(seed_notes, str):
        seeds_input = [seed_notes]
    else:
        seeds_input = list(seed_notes)

    seeds = [_normalize_path(s) for s in seeds_input if s and str(s).strip()]
    if not seeds or max_depth < 0:
        return Subgraph(nodes=[], edges=[], seed_notes=seeds, max_depth=max(0, max_depth))

    visited_nodes: set[str] = set(seeds)
    current_frontier: set[str] = set(seeds)
    collected_edges: list[GraphEdge] = []
    seen_edge_keys: set[tuple[str, str, str]] = set()

    # Prepare edge type filtering clause if specified
    type_clause = ""
    type_params: list[str] = []
    if edge_types is not None:
        type_params = [str(t) for t in edge_types]
        if type_params:
            placeholders = ",".join("?" for _ in type_params)
            type_clause = f" AND type IN ({placeholders})"

    # Breadth-first traversal up to max_depth hops
    for _depth in range(max_depth):
        if not current_frontier:
            break

        frontier_list = list(current_frontier)
        frontier_placeholders = ",".join("?" for _ in frontier_list)
        next_frontier: set[str] = set()

        if direction == "outgoing":
            sql = f"""
                SELECT id, source_id, target_id, type, weight, context_snippet
                FROM edges
                WHERE source_id IN ({frontier_placeholders}){type_clause}
                ORDER BY id ASC;
            """
            params: list[Any] = frontier_list + type_params
        elif direction == "incoming":
            sql = f"""
                SELECT id, source_id, target_id, type, weight, context_snippet
                FROM edges
                WHERE target_id IN ({frontier_placeholders}){type_clause}
                ORDER BY id ASC;
            """
            params = frontier_list + type_params
        else:  # "both"
            sql = f"""
                SELECT id, source_id, target_id, type, weight, context_snippet
                FROM edges
                WHERE (
                    source_id IN ({frontier_placeholders})
                    OR target_id IN ({frontier_placeholders})
                ){type_clause}
                ORDER BY id ASC;
            """
            params = frontier_list + frontier_list + type_params

        cursor = graph_store.conn.execute(sql, params)
        for row in cursor.fetchall():
            edge = GraphEdge(
                id=row["id"],
                source_id=row["source_id"],
                target_id=row["target_id"],
                type=row["type"],
                weight=row["weight"],
                context_snippet=row["context_snippet"],
            )
            edge_key = (edge.source_id, edge.target_id, edge.type)
            if edge_key not in seen_edge_keys:
                seen_edge_keys.add(edge_key)
                collected_edges.append(edge)

            # Discover neighbors incident to current frontier
            if edge.source_id in current_frontier:
                target = edge.target_id
                if not target.startswith("#") and target not in visited_nodes:
                    visited_nodes.add(target)
                    next_frontier.add(target)

            if direction in ("incoming", "both") and edge.target_id in current_frontier:
                source = edge.source_id
                if not source.startswith("#") and source not in visited_nodes:
                    visited_nodes.add(source)
                    next_frontier.add(source)

        current_frontier = next_frontier

    # Induce all internal cross-edges between any discovered nodes
    if len(visited_nodes) > 1:
        v_list = list(visited_nodes)
        v_placeholders = ",".join("?" for _ in v_list)
        internal_sql = f"""
            SELECT id, source_id, target_id, type, weight, context_snippet
            FROM edges
            WHERE source_id IN ({v_placeholders})
              AND target_id IN ({v_placeholders}){type_clause}
            ORDER BY id ASC;
        """
        internal_params = v_list + v_list + type_params
        for row in graph_store.conn.execute(internal_sql, internal_params).fetchall():
            edge = GraphEdge(
                id=row["id"],
                source_id=row["source_id"],
                target_id=row["target_id"],
                type=row["type"],
                weight=row["weight"],
                context_snippet=row["context_snippet"],
            )
            edge_key = (edge.source_id, edge.target_id, edge.type)
            if edge_key not in seen_edge_keys:
                seen_edge_keys.add(edge_key)
                collected_edges.append(edge)

    # Retrieve GraphNode objects for visited nodes
    nodes: list[GraphNode] = []
    found_node_ids: set[str] = set()

    if visited_nodes:
        v_list = list(visited_nodes)
        v_placeholders = ",".join("?" for _ in v_list)
        node_sql = f"""
            SELECT id, title, mtime, status, frontmatter_json
            FROM nodes
            WHERE id IN ({v_placeholders});
        """
        for row in graph_store.conn.execute(node_sql, v_list).fetchall():
            found_node_ids.add(row["id"])
            nodes.append(graph_store._row_to_node(row))

    # Add stub records for unresolved links or seed notes not present in nodes table
    for nid in visited_nodes:
        if nid not in found_node_ids:
            is_seed = nid in seeds
            if include_unresolved or is_seed:
                nodes.append(
                    GraphNode(
                        id=nid,
                        title=Path(nid).stem,
                        path=nid,
                        status="draft",
                        node_type="note" if is_seed else "unresolved",
                    )
                )

    # Sort nodes by ID for deterministic output
    nodes.sort(key=lambda n: n.id)

    return Subgraph(
        nodes=nodes,
        edges=collected_edges,
        seed_notes=seeds,
        max_depth=max_depth,
    )


def get_k_hop_neighbors(
    graph_store: SQLiteGraphStore,
    note_path: str,
    k: int = 1,
    direction: str = "both",
) -> set[str]:
    """
    Retrieve all note IDs reachable within k hops from an origin note (excluding the origin).

    Args:
        graph_store: SQLiteGraphStore instance.
        note_path: Origin note path.
        k: Maximum number of hops (k >= 1).
        direction: Direction of edges to follow ('both', 'outgoing', 'incoming').

    Returns:
        Set of reachable note path identifiers.
    """
    norm_path = _normalize_path(note_path)
    if k < 1 or not norm_path:
        return set()

    subgraph = expand_subgraph(
        graph_store=graph_store,
        seed_notes=[norm_path],
        max_depth=k,
        direction=direction,
        include_unresolved=True,
    )
    return subgraph.node_ids - {norm_path}


def get_1hop_neighbors(
    graph_store: SQLiteGraphStore,
    note_path: str,
    direction: str = "both",
) -> set[str]:
    """
    Retrieve all directly connected 1-hop neighbors of a note.

    Args:
        graph_store: SQLiteGraphStore instance.
        note_path: Origin note path.
        direction: Traversal direction ('both', 'outgoing', 'incoming').
    """
    return get_k_hop_neighbors(graph_store, note_path, k=1, direction=direction)


def get_2hop_neighbors(
    graph_store: SQLiteGraphStore,
    note_path: str,
    direction: str = "both",
    include_1hop: bool = True,
) -> set[str]:
    """
    Retrieve 2-hop neighbors of a note.

    Args:
        graph_store: SQLiteGraphStore instance.
        note_path: Origin note path.
        direction: Traversal direction ('both', 'outgoing', 'incoming').
        include_1hop: If True, returns union of 1-hop and 2-hop neighbors.
            If False, returns strictly 2-hop neighbors excluding 1-hop neighbors.
    """
    norm_path = _normalize_path(note_path)
    if not norm_path:
        return set()

    neighbors_2hop = get_k_hop_neighbors(graph_store, norm_path, k=2, direction=direction)
    if include_1hop:
        return neighbors_2hop

    neighbors_1hop = get_1hop_neighbors(graph_store, norm_path, direction=direction)
    return neighbors_2hop - neighbors_1hop


def compute_neighborhood_overlap(neighbors_a: set[str], neighbors_b: set[str]) -> float:
    """
    Compute Jaccard similarity index between two neighborhood sets.

    Returns:
        Float value in [0.0, 1.0].
    """
    if not neighbors_a or not neighbors_b:
        return 0.0
    intersection = len(neighbors_a & neighbors_b)
    union = len(neighbors_a | neighbors_b)
    return float(intersection) / float(union) if union > 0 else 0.0


def compute_shared_connections(
    graph_store: SQLiteGraphStore,
    candidate_notes: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """
    Analyze structural connections and neighborhood overlaps among a set of candidate notes.

    For each note in the candidate set, identifies:
    - direct_connections: Other candidates directly linked (1-hop).
    - indirect_connections: Other candidates reachable within 2 hops (not directly linked).
    - shared_neighbors: Mapping of other candidate -> set of intermediate 1-hop neighbors shared.
    - co_occurrence_count: Total count of distinct candidate notes connected directly or indirectly.

    Args:
        graph_store: SQLiteGraphStore instance.
        candidate_notes: Sequence of relative note paths to evaluate.

    Returns:
        Dictionary mapping note path to structural connectivity metrics.
    """
    norm_candidates = [_normalize_path(c) for c in candidate_notes if c and str(c).strip()]
    unique_candidates = list(dict.fromkeys(norm_candidates))

    # Precompute 1-hop and strictly 2-hop neighborhoods
    n1_map: dict[str, set[str]] = {}
    n2_strict_map: dict[str, set[str]] = {}
    for c in unique_candidates:
        n1 = get_1hop_neighbors(graph_store, c, direction="both")
        n1_map[c] = n1
        n2_strict = get_2hop_neighbors(graph_store, c, direction="both", include_1hop=False)
        n2_strict_map[c] = n2_strict

    results: dict[str, dict[str, Any]] = {}
    for c in unique_candidates:
        other_candidates = [o for o in unique_candidates if o != c]
        direct: set[str] = set()
        indirect: set[str] = set()
        shared: dict[str, set[str]] = {}

        for o in other_candidates:
            is_direct = o in n1_map[c]
            common_neighbors = n1_map[c] & n1_map[o]

            if is_direct:
                direct.add(o)
            elif o in n2_strict_map[c] or common_neighbors:
                indirect.add(o)

            if common_neighbors:
                shared[o] = common_neighbors

        all_connected = direct | indirect
        results[c] = {
            "direct_connections": direct,
            "indirect_connections": indirect,
            "shared_neighbors": shared,
            "co_occurrence_count": len(all_connected),
        }

    return results
