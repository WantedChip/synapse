"""
Vault decay scanner for identifying stale unreviewed drafts, abandoned agent branches,
dangling wikilinks, orphan notes, and semantic contradiction candidates.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field

from synapse.storage.graph_store import SQLiteGraphStore, _normalize_path
from synapse.storage.vector import LanceVectorStore
from synapse.write.git_manager import GitWorktreeManager, VaultNotGitRepositoryError

logger = logging.getLogger(__name__)

DEFAULT_MAX_DRAFT_AGE_DAYS = 14
DEFAULT_BRANCH_AGE_DAYS = 7
DEFAULT_SIMILARITY_THRESHOLD = 0.88


class StaleDraft(BaseModel):
    """Represents a draft note whose modification age exceeds review threshold."""

    model_config = ConfigDict(extra="ignore")

    path: str
    title: str
    status: str = "draft"
    mtime: float = 0.0
    age_days: float = 0.0
    last_modified: str = ""
    tags: list[str] = Field(default_factory=list)


class AbandonedBranch(BaseModel):
    """Represents an unmerged agent session branch older than the abandoned threshold."""

    model_config = ConfigDict(extra="ignore")

    branch: str
    agent_id: str
    session_id: str
    age_days: float = 0.0
    commit_sha: str = ""
    commit_message: str = ""
    timestamp: str = ""
    author: str = ""


class DanglingLink(BaseModel):
    """Represents a wikilink pointing to a non-existent note target."""

    model_config = ConfigDict(extra="ignore")

    source_path: str
    target: str
    context_snippet: str | None = None


class OrphanNote(BaseModel):
    """Represents an isolated note with zero incoming and zero outgoing links."""

    model_config = ConfigDict(extra="ignore")

    path: str
    title: str
    status: str = "draft"
    mtime: float = 0.0
    tags: list[str] = Field(default_factory=list)


class ContradictionCandidate(BaseModel):
    """Represents a pair of semantically similar notes without an explicit revision link."""

    model_config = ConfigDict(extra="ignore")

    note_a: str
    note_b: str
    similarity: float
    reason: str
    tags_a: list[str] = Field(default_factory=list)
    tags_b: list[str] = Field(default_factory=list)
    snippet_a: str | None = None
    snippet_b: str | None = None
    different_tags: bool = False


class DecayReport(BaseModel):
    """Structured report produced by vault decay scanning."""

    model_config = ConfigDict(extra="ignore")

    vault_path: str
    scanned_at: str
    max_draft_age_days: int = DEFAULT_MAX_DRAFT_AGE_DAYS
    branch_age_days: int = DEFAULT_BRANCH_AGE_DAYS
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    stale_drafts: list[StaleDraft] = Field(default_factory=list)
    abandoned_branches: list[AbandonedBranch] = Field(default_factory=list)
    dangling_links: list[DanglingLink] = Field(default_factory=list)
    orphan_notes: list[OrphanNote] = Field(default_factory=list)
    contradiction_candidates: list[ContradictionCandidate] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two numeric vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=False):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return float(dot / (math.sqrt(norm_a) * math.sqrt(norm_b)))


def _resolve_now_timestamp(as_of: float | datetime | None = None) -> float:
    """Resolve reference timestamp for age calculations."""
    if as_of is None:
        return time.time()
    if isinstance(as_of, datetime):
        return as_of.timestamp()
    return float(as_of)


class DecayScanner:
    """
    Decay scanner that identifies stale unreviewed drafts, abandoned agent branches,
    dangling wikilinks, orphan notes, and semantic contradiction candidates across a vault.
    """

    def __init__(
        self,
        vault_path: str | Path,
        database_dir: str | Path | None = None,
        graph_store: SQLiteGraphStore | None = None,
        vector_store: LanceVectorStore | None = None,
        git_manager: GitWorktreeManager | None = None,
    ) -> None:
        self.vault_path = Path(vault_path).expanduser().resolve()
        if not self.vault_path.exists():
            raise FileNotFoundError(f"Vault path does not exist: {self.vault_path}")
        if not self.vault_path.is_dir():
            raise ValueError(f"Vault path is not a directory: {self.vault_path}")

        if database_dir is not None:
            self.database_dir = Path(database_dir).expanduser().resolve()
        elif (self.vault_path / ".synapse").is_dir():
            self.database_dir = (self.vault_path / ".synapse").resolve()
        else:
            self.database_dir = (Path.home() / ".synapse").resolve()

        self._graph_store_external = graph_store is not None
        self._vector_store_external = vector_store is not None
        self._git_manager_external = git_manager is not None

        # 1. Graph Store
        if graph_store is not None:
            self.graph_store: SQLiteGraphStore | None = graph_store
        else:
            db_file = self.database_dir / "graph.db"
            if db_file.exists() or database_dir is not None:
                try:
                    self.graph_store = SQLiteGraphStore(database_dir=self.database_dir)
                except Exception as e:
                    logger.warning("Could not initialize graph store: %s", e)
                    self.graph_store = None
            else:
                self.graph_store = None

        # 2. Vector Store
        if vector_store is not None:
            self.vector_store: LanceVectorStore | None = vector_store
        else:
            lance_dir = self.database_dir / "lancedb"
            if lance_dir.exists() or database_dir is not None:
                try:
                    self.vector_store = LanceVectorStore(database_dir=self.database_dir)
                except Exception as e:
                    logger.warning("Could not initialize vector store: %s", e)
                    self.vector_store = None
            else:
                self.vector_store = None

        # 3. Git Manager
        if git_manager is not None:
            self.git_manager: GitWorktreeManager | None = git_manager
        else:
            git_dir = self.vault_path / ".git"
            if git_dir.exists():
                try:
                    self.git_manager = GitWorktreeManager(vault_path=self.vault_path)
                except (VaultNotGitRepositoryError, Exception) as e:
                    logger.warning("Could not initialize git manager: %s", e)
                    self.git_manager = None
            else:
                self.git_manager = None

    def scan_stale_drafts(
        self,
        max_age_days: int = DEFAULT_MAX_DRAFT_AGE_DAYS,
        now: float | None = None,
    ) -> list[StaleDraft]:
        """
        Scan SQLite nodes table for notes with status 'draft' where modification time
        exceeds max_age_days.
        """
        if self.graph_store is None:
            return []

        cur_time = now if now is not None else time.time()
        cursor = self.graph_store.conn.execute(
            """
            SELECT id, title, mtime, status, frontmatter_json
            FROM nodes
            WHERE status = 'draft'
            ORDER BY mtime ASC;
            """
        )

        stale_drafts: list[StaleDraft] = []
        for row in cursor.fetchall():
            node_id = str(row["id"])
            title = str(row["title"])
            status = str(row["status"])
            mtime = float(row["mtime"]) if row["mtime"] is not None else 0.0

            # If mtime in DB is missing or 0.0, fallback to file mtime on disk
            if mtime <= 0.0:
                disk_path = self.vault_path / node_id
                if not disk_path.exists() and not node_id.endswith(".md"):
                    disk_path = self.vault_path / f"{node_id}.md"
                if disk_path.exists():
                    try:
                        mtime = disk_path.stat().st_mtime
                    except OSError:
                        pass

            if mtime > 0.0:
                age_days = (cur_time - mtime) / 86400.0
                last_modified_str = datetime.fromtimestamp(mtime, tz=UTC).isoformat()
            else:
                age_days = float(max_age_days + 1.0)
                last_modified_str = "unknown"

            if age_days >= max_age_days:
                node = self.graph_store.get_node(node_id)
                tags = node.tags if node else []
                stale_drafts.append(
                    StaleDraft(
                        path=node_id,
                        title=title,
                        status=status,
                        mtime=mtime,
                        age_days=round(age_days, 2),
                        last_modified=last_modified_str,
                        tags=tags,
                    )
                )

        stale_drafts.sort(key=lambda d: d.age_days, reverse=True)
        return stale_drafts

    def scan_abandoned_branches(
        self,
        branch_age_days: int = DEFAULT_BRANCH_AGE_DAYS,
        now: float | None = None,
    ) -> list[AbandonedBranch]:
        """
        Query git manager for unmerged agent/*/* branches created or active more than
        branch_age_days ago.
        """
        if self.git_manager is None or not self.git_manager.has_commits():
            return []

        cur_time = now if now is not None else time.time()
        repo = self.git_manager.primary_repo
        base_branch = self.git_manager.get_default_branch()

        try:
            base_commit = repo.commit(base_branch)
        except Exception as e:
            logger.warning("Could not resolve base branch '%s': %s", base_branch, e)
            return []

        abandoned_branches: list[AbandonedBranch] = []
        candidate_branches = self.git_manager.list_session_branches()

        for branch_name in candidate_branches:
            parts = branch_name.split("/")
            if len(parts) < 3 or parts[0] != "agent":
                continue

            agent_id = parts[1]
            session_id = "/".join(parts[2:])

            try:
                branch_commit = repo.commit(branch_name)
            except Exception as e:
                logger.warning("Could not inspect branch '%s': %s", branch_name, e)
                continue

            # Check if branch has been merged into base branch
            try:
                if repo.is_ancestor(branch_commit, base_commit):
                    continue
            except Exception:
                pass

            # Calculate branch age from commits
            commit_date = float(branch_commit.committed_date)
            creation_date = commit_date
            try:
                branch_commits = list(repo.iter_commits(f"{base_branch}..{branch_name}"))
                if branch_commits:
                    creation_date = float(branch_commits[-1].authored_date)
            except Exception:
                pass

            # Evaluate age based on creation date or commit date
            age_days = (cur_time - creation_date) / 86400.0
            if age_days >= branch_age_days:
                author_name = branch_commit.author.name or agent_id
                author_email = branch_commit.author.email
                author_str = f"{author_name} <{author_email}>" if author_email else author_name

                dt = branch_commit.authored_datetime
                ts_str = (
                    dt.astimezone(UTC).isoformat()
                    if dt.tzinfo
                    else dt.replace(tzinfo=UTC).isoformat()
                )

                msg = branch_commit.message
                commit_msg = (
                    msg.decode("utf-8", errors="replace").strip()
                    if isinstance(msg, bytes)
                    else str(msg or "").strip()
                )

                abandoned_branches.append(
                    AbandonedBranch(
                        branch=branch_name,
                        agent_id=agent_id,
                        session_id=session_id,
                        age_days=round(age_days, 2),
                        commit_sha=branch_commit.hexsha,
                        commit_message=commit_msg,
                        timestamp=ts_str,
                        author=author_str,
                    )
                )

        abandoned_branches.sort(key=lambda b: b.age_days, reverse=True)
        return abandoned_branches

    def scan_dangling_links(self) -> list[DanglingLink]:
        """
        Scan for wikilinks pointing to non-existent notes in the vault.
        """
        if self.graph_store is None:
            return []

        # 1. Fetch all indexed node IDs from graph store
        cursor = self.graph_store.conn.execute("SELECT id FROM nodes;")
        indexed_ids = {row["id"] for row in cursor.fetchall()}

        indexed_lookup: set[str] = set()
        for nid in indexed_ids:
            norm = _normalize_path(nid)
            indexed_lookup.add(norm)
            indexed_lookup.add(norm.lower())
            if norm.endswith(".md"):
                stem_path = norm[:-3]
                indexed_lookup.add(stem_path)
                indexed_lookup.add(stem_path.lower())
            stem = Path(norm).stem
            indexed_lookup.add(stem)
            indexed_lookup.add(stem.lower())

        # 2. Query all wikilink edges
        edge_cursor = self.graph_store.conn.execute(
            """
            SELECT source_id, target_id, context_snippet
            FROM edges
            WHERE type = 'wikilink'
            ORDER BY source_id ASC, target_id ASC;
            """
        )

        dangling_links: list[DanglingLink] = []
        seen: set[tuple[str, str]] = set()

        for row in edge_cursor.fetchall():
            source_id = str(row["source_id"])
            target_id = str(row["target_id"])
            context_snippet = row["context_snippet"]

            norm_target = _normalize_path(target_id)
            if norm_target.startswith("#"):
                continue

            target_base, _, _ = norm_target.partition("#")
            target_base = target_base.strip()
            if not target_base:
                continue

            # Check in-graph resolution
            exists = (
                target_base in indexed_lookup
                or target_base.lower() in indexed_lookup
                or f"{target_base}.md" in indexed_lookup
                or f"{target_base}.md".lower() in indexed_lookup
            )
            if target_base.endswith(".md"):
                base_without_md = target_base[:-3]
                if base_without_md in indexed_lookup or base_without_md.lower() in indexed_lookup:
                    exists = True

            # Check filesystem resolution in primary vault
            if not exists:
                fs_target = self.vault_path / target_base
                fs_target_md = self.vault_path / f"{target_base}.md"
                if fs_target.exists() or fs_target_md.exists():
                    exists = True
                elif target_base.endswith(".md") and (self.vault_path / target_base[:-3]).exists():
                    exists = True

            if not exists:
                link_key = (source_id, norm_target)
                if link_key not in seen:
                    seen.add(link_key)
                    dangling_links.append(
                        DanglingLink(
                            source_path=source_id,
                            target=norm_target,
                            context_snippet=context_snippet,
                        )
                    )

        return dangling_links

    def scan_orphan_notes(self) -> list[OrphanNote]:
        """
        Scan for orphan notes having 0 incoming and 0 outgoing links across the vault.
        """
        if self.graph_store is None:
            return []

        all_nodes = self.graph_store.list_nodes()
        orphan_notes: list[OrphanNote] = []

        for node in all_nodes:
            norm_id = _normalize_path(node.id)
            alt_id = norm_id[:-3] if norm_id.endswith(".md") else f"{norm_id}.md"
            stem_id = Path(norm_id).stem

            # Outgoing links to other notes (excluding self-links)
            cur_out = self.graph_store.conn.execute(
                """
                SELECT COUNT(*) AS c FROM edges
                WHERE source_id = ?
                  AND type IN ('wikilink', 'supersedes')
                  AND target_id != ? AND target_id != ? AND target_id != ?;
                """,
                (norm_id, norm_id, alt_id, stem_id),
            )
            out_count = int(cur_out.fetchone()["c"])

            # Incoming links from other notes (excluding self-links)
            cur_in = self.graph_store.conn.execute(
                """
                SELECT COUNT(*) AS c FROM edges
                WHERE (target_id = ? OR target_id = ? OR target_id = ?)
                  AND type IN ('wikilink', 'supersedes')
                  AND source_id != ? AND source_id != ? AND source_id != ?;
                """,
                (norm_id, alt_id, stem_id, norm_id, alt_id, stem_id),
            )
            in_count = int(cur_in.fetchone()["c"])

            if out_count == 0 and in_count == 0:
                orphan_notes.append(
                    OrphanNote(
                        path=norm_id,
                        title=node.title,
                        status=node.status,
                        mtime=node.mtime or 0.0,
                        tags=node.tags,
                    )
                )

        orphan_notes.sort(key=lambda n: n.path)
        return orphan_notes

    def scan_contradiction_candidates(
        self,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> list[ContradictionCandidate]:
        """
        Identify potentially contradictory notes: detect notes sharing similar semantic
        vector embeddings (> similarity_threshold cosine similarity) without an explicit
        supersedes revision link.
        """
        if self.vector_store is None or self.vector_store.count() == 0:
            return []

        try:
            arrow_tbl = self.vector_store.table.to_arrow()
            records = arrow_tbl.to_pylist()
        except Exception as e:
            logger.warning("Failed to extract chunks from vector store: %s", e)
            return []

        if not records:
            return []

        # Group chunks by normalized note path
        notes_chunks: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            np = _normalize_path(str(rec.get("note_path", "")))
            if not np:
                continue
            notes_chunks.setdefault(np, []).append(rec)

        note_paths = sorted(notes_chunks.keys())
        if len(note_paths) < 2:
            return []

        # Load graph nodes metadata for quick lookup
        graph_nodes: dict[str, Any] = {}
        if self.graph_store:
            for np in note_paths:
                node = self.graph_store.get_node(np)
                if node:
                    graph_nodes[np] = node

        contradictions: list[ContradictionCandidate] = []
        seen_pairs: set[tuple[str, str]] = set()

        negation_pattern = re.compile(
            r"\b(not|never|no|false|deprecated|disproved|disabled|abandoned|"
            r"invalid|incompatible|reject|rejected|fails|unsupported|drops|removed|"
            r"broken|incorrect|obsolete|superseded)\b",
            re.IGNORECASE,
        )

        for i in range(len(note_paths)):
            path_a = note_paths[i]
            chunks_a = notes_chunks[path_a]
            node_a = graph_nodes.get(path_a)
            tags_a = set(node_a.tags) if node_a else set(chunks_a[0].get("tags") or [])

            for j in range(i + 1, len(note_paths)):
                path_b = note_paths[j]
                pair_key = (path_a, path_b)
                if pair_key in seen_pairs:
                    continue

                node_b = graph_nodes.get(path_b)

                # Check if an explicit supersedes link exists between path_a and path_b
                is_explicitly_linked = False
                if self.graph_store:
                    alt_a = path_a[:-3] if path_a.endswith(".md") else f"{path_a}.md"
                    alt_b = path_b[:-3] if path_b.endswith(".md") else f"{path_b}.md"

                    cur_sup = self.graph_store.conn.execute(
                        """
                        SELECT COUNT(*) AS c FROM edges
                        WHERE type = 'supersedes'
                          AND (
                            (source_id IN (?, ?) AND target_id IN (?, ?))
                            OR
                            (source_id IN (?, ?) AND target_id IN (?, ?))
                          );
                        """,
                        (path_a, alt_a, path_b, alt_b, path_b, alt_b, path_a, alt_a),
                    )
                    if int(cur_sup.fetchone()["c"]) > 0:
                        is_explicitly_linked = True

                    if not is_explicitly_linked and node_a and node_a.superseded_by:
                        if node_a.superseded_by in (path_b, alt_b, Path(path_b).stem):
                            is_explicitly_linked = True

                    if not is_explicitly_linked and node_b and node_b.superseded_by:
                        if node_b.superseded_by in (path_a, alt_a, Path(path_a).stem):
                            is_explicitly_linked = True

                if is_explicitly_linked:
                    continue

                # Compute maximum chunk-to-chunk cosine similarity between notes A and B
                max_sim = 0.0
                best_ca: dict[str, Any] | None = None
                best_cb: dict[str, Any] | None = None

                chunks_b = notes_chunks[path_b]
                for ca in chunks_a:
                    va = ca.get("vector")
                    if not va:
                        continue
                    for cb in chunks_b:
                        vb = cb.get("vector")
                        if not vb:
                            continue
                        sim = _cosine_similarity(va, vb)
                        if sim > max_sim:
                            max_sim = sim
                            best_ca = ca
                            best_cb = cb

                if max_sim >= similarity_threshold:
                    tags_b = set(node_b.tags) if node_b else set(chunks_b[0].get("tags") or [])
                    different_tags = tags_a != tags_b

                    snippet_a = str(best_ca.get("content", ""))[:240] if best_ca else ""
                    snippet_b = str(best_cb.get("content", ""))[:240] if best_cb else ""

                    has_neg_a = bool(negation_pattern.search(snippet_a))
                    has_neg_b = bool(negation_pattern.search(snippet_b))
                    opposite_claims = has_neg_a != has_neg_b

                    if different_tags and opposite_claims:
                        reason = (
                            f"High semantic similarity ({max_sim:.3f}) with differing tags "
                            f"({sorted(tags_a)} vs {sorted(tags_b)}) and conflicting claims"
                        )
                    elif different_tags:
                        reason = (
                            f"High semantic similarity ({max_sim:.3f}) with differing tags "
                            f"({sorted(tags_a)} vs {sorted(tags_b)}) without a supersedes link"
                        )
                    elif opposite_claims:
                        reason = (
                            f"High semantic similarity ({max_sim:.3f}) with potentially "
                            "conflicting claims without a supersedes link"
                        )
                    else:
                        reason = (
                            f"High semantic similarity ({max_sim:.3f}) "
                            "without an explicit revision link"
                        )

                    seen_pairs.add(pair_key)
                    contradictions.append(
                        ContradictionCandidate(
                            note_a=path_a,
                            note_b=path_b,
                            similarity=round(max_sim, 4),
                            reason=reason,
                            tags_a=sorted(tags_a),
                            tags_b=sorted(tags_b),
                            snippet_a=snippet_a,
                            snippet_b=snippet_b,
                            different_tags=different_tags,
                        )
                    )

        contradictions.sort(key=lambda c: c.similarity, reverse=True)
        return contradictions

    def scan(
        self,
        max_draft_age_days: int = DEFAULT_MAX_DRAFT_AGE_DAYS,
        branch_age_days: int = DEFAULT_BRANCH_AGE_DAYS,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        as_of: float | datetime | None = None,
    ) -> dict[str, Any]:
        """
        Execute full vault decay scan and return comprehensive structured report dictionary.
        """
        now = _resolve_now_timestamp(as_of)
        scanned_at_iso = datetime.fromtimestamp(now, tz=UTC).isoformat()

        stale_drafts = self.scan_stale_drafts(max_age_days=max_draft_age_days, now=now)
        abandoned_branches = self.scan_abandoned_branches(branch_age_days=branch_age_days, now=now)
        dangling_links = self.scan_dangling_links()
        orphan_notes = self.scan_orphan_notes()
        contradiction_candidates = self.scan_contradiction_candidates(
            similarity_threshold=similarity_threshold
        )

        summary = {
            "total_stale_drafts": len(stale_drafts),
            "total_abandoned_branches": len(abandoned_branches),
            "total_dangling_links": len(dangling_links),
            "total_orphan_notes": len(orphan_notes),
            "total_contradiction_candidates": len(contradiction_candidates),
            "vault_path": str(self.vault_path),
            "scanned_at": scanned_at_iso,
        }

        report = DecayReport(
            vault_path=str(self.vault_path),
            scanned_at=scanned_at_iso,
            max_draft_age_days=max_draft_age_days,
            branch_age_days=branch_age_days,
            similarity_threshold=similarity_threshold,
            stale_drafts=stale_drafts,
            abandoned_branches=abandoned_branches,
            dangling_links=dangling_links,
            orphan_notes=orphan_notes,
            contradiction_candidates=contradiction_candidates,
            summary=summary,
        )

        return report.model_dump()

    def close(self) -> None:
        """Close opened internal resources and file handles."""
        if not self._graph_store_external and self.graph_store is not None:
            try:
                self.graph_store.close()
            except Exception:
                pass
            self.graph_store = None

        if not self._git_manager_external and self.git_manager is not None:
            try:
                self.git_manager.close()
            except Exception:
                pass
            self.git_manager = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


def scan_decay(
    vault_path: str | Path,
    max_draft_age_days: int = DEFAULT_MAX_DRAFT_AGE_DAYS,
    branch_age_days: int = DEFAULT_BRANCH_AGE_DAYS,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    database_dir: str | Path | None = None,
    graph_store: SQLiteGraphStore | None = None,
    vector_store: LanceVectorStore | None = None,
    git_manager: GitWorktreeManager | None = None,
    as_of: float | datetime | None = None,
) -> dict[str, Any]:
    """
    Scan a vault for stale drafts, abandoned agent branches, dangling wikilinks,
    orphan notes, and semantic contradiction candidates.

    Args:
        vault_path: Path to root Obsidian vault.
        max_draft_age_days: Maximum draft age in days before flagging (default: 14).
        branch_age_days: Maximum unmerged branch age in days before flagging (default: 7).
        similarity_threshold: Cosine similarity cutoff for contradiction candidates (default: 0.88).
        database_dir: Optional database directory path.
        graph_store: Injected SQLiteGraphStore instance.
        vector_store: Injected LanceVectorStore instance.
        git_manager: Injected GitWorktreeManager instance.
        as_of: Optional point-in-time timestamp or datetime for deterministic evaluation.

    Returns:
        Structured operational report summary dictionary.
    """
    with DecayScanner(
        vault_path=vault_path,
        database_dir=database_dir,
        graph_store=graph_store,
        vector_store=vector_store,
        git_manager=git_manager,
    ) as scanner:
        return scanner.scan(
            max_draft_age_days=max_draft_age_days,
            branch_age_days=branch_age_days,
            similarity_threshold=similarity_threshold,
            as_of=as_of,
        )


def format_decay_report(report: dict[str, Any]) -> str:
    """
    Format a decay scan report dictionary into a clean, human-readable operational Markdown summary.
    """
    stale_drafts = report.get("stale_drafts", [])
    abandoned_branches = report.get("abandoned_branches", [])
    dangling_links = report.get("dangling_links", [])
    orphan_notes = report.get("orphan_notes", [])
    contradictions = report.get("contradiction_candidates", [])

    draft_limit = report.get("max_draft_age_days", 14)
    branch_limit = report.get("branch_age_days", 7)
    sim_threshold = report.get("similarity_threshold", 0.88)

    lines: list[str] = [
        "# Synapse Vault Decay Audit Report",
        "",
        f"- **Vault Path:** `{report.get('vault_path', 'unknown')}`",
        f"- **Scanned At:** {report.get('scanned_at', 'unknown')}",
        f"- **Stale Drafts (> {draft_limit}d):** {len(stale_drafts)}",
        f"- **Abandoned Branches (> {branch_limit}d):** {len(abandoned_branches)}",
        f"- **Dangling Wikilinks:** {len(dangling_links)}",
        f"- **Orphan Notes:** {len(orphan_notes)}",
        f"- **Contradiction Candidates (> {sim_threshold:.2f}):** {len(contradictions)}",
        "",
        "---",
        "",
    ]

    # 1. Stale Drafts
    lines.append(f"## 1. Stale Unreviewed Drafts ({len(stale_drafts)})")
    if stale_drafts:
        for d in stale_drafts:
            tags_str = ", ".join(f"`#{t}`" for t in d.get("tags", [])) if d.get("tags") else "none"
            lines.append(
                f"- **`{d.get('path')}`** — {d.get('title')} "
                f"(age: {d.get('age_days')}d, modified: {d.get('last_modified')}, tags: {tags_str})"
            )
    else:
        lines.append("*No stale drafts found.*")
    lines.append("")

    # 2. Abandoned Branches
    lines.append(f"## 2. Abandoned Agent Branches ({len(abandoned_branches)})")
    if abandoned_branches:
        for b in abandoned_branches:
            lines.append(
                f"- **`{b.get('branch')}`** — agent: `{b.get('agent_id')}`, "
                f"age: {b.get('age_days')} days, commit: `{b.get('commit_sha')[:8]}`, "
                f'msg: *"{b.get("commit_message")}"*'
            )
    else:
        lines.append("*No abandoned agent branches found.*")
    lines.append("")

    # 3. Dangling Wikilinks
    lines.append(f"## 3. Dangling Wikilinks ({len(dangling_links)})")
    if dangling_links:
        for dl in dangling_links:
            snippet_str = f' (*"{dl.get("context_snippet")}"*)' if dl.get("context_snippet") else ""
            lines.append(
                f"- In `{dl.get('source_path')}`: broken link to "
                f"`[[{dl.get('target')}]]`{snippet_str}"
            )
    else:
        lines.append("*No dangling wikilinks found.*")
    lines.append("")

    # 4. Orphan Notes
    lines.append(f"## 4. Orphan Notes ({len(orphan_notes)})")
    if orphan_notes:
        for o in orphan_notes:
            tags_str = ", ".join(f"`#{t}`" for t in o.get("tags", [])) if o.get("tags") else "none"
            lines.append(
                f"- **`{o.get('path')}`** — {o.get('title')} "
                f"(status: `{o.get('status')}`, tags: {tags_str})"
            )
    else:
        lines.append("*No orphan notes found.*")
    lines.append("")

    # 5. Contradiction Candidates
    lines.append(f"## 5. Contradiction Candidates ({len(contradictions)})")
    if contradictions:
        for c in contradictions:
            lines.append(
                f"- **`{c.get('note_a')}`** ↔ **`{c.get('note_b')}`** "
                f"(cosine similarity: `{c.get('similarity'):.3f}`)"
            )
            lines.append(f"  - *Reason:* {c.get('reason')}")
            if c.get("tags_a") or c.get("tags_b"):
                lines.append(f"  - *Tags:* `{c.get('tags_a')}` vs `{c.get('tags_b')}`")
    else:
        lines.append("*No unlinked contradiction candidates found.*")
    lines.append("")

    return "\n".join(lines)
