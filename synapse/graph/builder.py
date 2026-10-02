"""Wikilink and tag parsing, link resolution, and graph ingestion builder for Obsidian notes."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from synapse.models import GraphEdge, GraphNode, NoteMetadata
from synapse.storage.graph_store import SQLiteGraphStore, _normalize_path

logger = logging.getLogger(__name__)

# Wikilink pattern matching standard [[Target]], piped [[Target|Alias]], and embeds ![[Target]]
WIKILINK_PATTERN = re.compile(
    r"(?<!\[)(?P<embed>!)?\[\[(?P<target>[^\[\]|\r\n]+?)(?:\|(?P<alias>[^\[\]\r\n]+?))?\]\](?!\])"
)

# Inline markdown tag pattern (e.g. #tag, #nested/tag, #tag-1)
# Requires at least one leading non-numeric character, not preceded by word characters,
# and not followed by alphanumeric tag continuations.
INLINE_TAG_PATTERN = re.compile(
    r"(?:^|(?<=[\s(\[{<\"']))#([a-zA-Z_\u0080-\uffff][a-zA-Z0-9_\-\u0080-\uffff]*(?:/[a-zA-Z0-9_\-\u0080-\uffff]+)*)(?=$|[\s)\]}>\"',.!?:;])"
)


class WikilinkMatch(BaseModel):
    """Represents a parsed wikilink occurrence in note text."""

    raw: str
    target: str
    anchor: str | None = None
    alias: str | None = None
    context_snippet: str | None = None
    start_pos: int = 0
    end_pos: int = 0
    is_embed: bool = False


class TagMatch(BaseModel):
    """Represents an inline tag occurrence in note text."""

    tag: str
    raw: str
    context_snippet: str | None = None
    start_pos: int = 0
    end_pos: int = 0


class ResolvedLink(BaseModel):
    """Represents a wikilink resolved to a vault note path."""

    target_path: str
    original_target: str
    anchor: str | None = None
    alias: str | None = None
    context_snippet: str | None = None
    is_resolved: bool = True
    is_embed: bool = False


def mask_code_spans(text: str) -> str:
    """
    Replace contents of fenced code blocks and inline code with spaces.

    Preserves line breaks and exact character indices so extracted match spans
    map precisely to the original source text.
    """
    lines = text.splitlines(keepends=True)
    masked_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines:
        stripped_left = line.lstrip(" ")
        indent = len(line) - len(stripped_left)
        if not in_fence:
            if indent <= 3 and (stripped_left.startswith("```") or stripped_left.startswith("~~~")):
                f_char = stripped_left[0]
                f_len = 0
                while f_len < len(stripped_left) and stripped_left[f_len] == f_char:
                    f_len += 1
                in_fence = True
                fence_char = f_char
                fence_len = f_len
                # Mask opening line except newline
                newline_part = "\n" if line.endswith("\n") else ""
                char_count = len(line) - len(newline_part)
                masked_lines.append(" " * char_count + newline_part)
            else:
                masked_lines.append(line)
        else:
            # Inside fence
            if indent <= 3 and stripped_left.startswith(fence_char * fence_len):
                in_fence = False
                newline_part = "\n" if line.endswith("\n") else ""
                char_count = len(line) - len(newline_part)
                masked_lines.append(" " * char_count + newline_part)
            else:
                newline_part = "\n" if line.endswith("\n") else ""
                char_count = len(line) - len(newline_part)
                masked_lines.append(" " * char_count + newline_part)

    masked_text = "".join(masked_lines)

    # Second pass: mask inline backtick spans
    def _mask_inline(m: re.Match[str]) -> str:
        raw = m.group(0)
        return "".join("\n" if c == "\n" else " " for c in raw)

    masked_text = re.sub(r"(`+)(?:[^\n`]|[\r\n])+?\1", _mask_inline, masked_text)
    return masked_text


def extract_context_snippet(
    text: str,
    start_pos: int,
    end_pos: int,
    max_length: int = 240,
) -> str:
    """Extract a concise context snippet surrounding a match location."""
    line_start = text.rfind("\n", 0, start_pos)
    line_start = 0 if line_start == -1 else line_start + 1

    line_end = text.find("\n", end_pos)
    line_end = len(text) if line_end == -1 else line_end

    line = text[line_start:line_end].strip()

    # Clean leading list markers
    cleaned_line = re.sub(r"^([*+\-]|\d+\.)\s+", "", line)

    if len(cleaned_line) <= max_length:
        return cleaned_line

    rel_start = max(0, start_pos - line_start)
    rel_end = min(len(line), end_pos - line_start)

    half = max((max_length - (rel_end - rel_start) - 6) // 2, 20)
    win_start = max(0, rel_start - half)
    win_end = min(len(line), rel_end + half)

    snippet = line[win_start:win_end].strip()
    prefix = "..." if win_start > 0 else ""
    suffix = "..." if win_end < len(line) else ""
    return f"{prefix}{snippet}{suffix}"


def parse_wikilinks(text: str) -> list[WikilinkMatch]:
    """
    Extract all wikilinks from markdown text outside code fences.

    Supports [[Note]], [[Note|Alias]], [[Note#Header]], and [[Note#Header|Alias]].
    """
    masked = mask_code_spans(text)
    matches: list[WikilinkMatch] = []

    for m in WIKILINK_PATTERN.finditer(masked):
        raw_target = m.group("target").strip()
        raw_alias = m.group("alias")
        is_embed = bool(m.group("embed"))

        target_base, _, anchor = raw_target.partition("#")
        target_base = target_base.strip()
        anchor_clean = anchor.strip() if anchor else None
        alias_clean = raw_alias.strip() if raw_alias else None

        if not target_base and not anchor_clean:
            continue

        snippet = extract_context_snippet(text, m.start(), m.end())

        matches.append(
            WikilinkMatch(
                raw=m.group(0),
                target=target_base,
                anchor=anchor_clean,
                alias=alias_clean,
                context_snippet=snippet,
                start_pos=m.start(),
                end_pos=m.end(),
                is_embed=is_embed,
            )
        )

    return matches


def parse_inline_tags(text: str) -> list[TagMatch]:
    """Extract all inline markdown tags (#tag) outside code fences."""
    masked = mask_code_spans(text)
    matches: list[TagMatch] = []

    for m in INLINE_TAG_PATTERN.finditer(masked):
        tag_str = m.group(1).strip()
        if not tag_str:
            continue

        snippet = extract_context_snippet(text, m.start(), m.end())
        matches.append(
            TagMatch(
                tag=tag_str,
                raw=f"#{tag_str}",
                context_snippet=snippet,
                start_pos=m.start(),
                end_pos=m.end(),
            )
        )

    return matches


def parse_tags(
    text: str,
    frontmatter_tags: Sequence[str] | None = None,
) -> list[str]:
    """
    Extract and combine inline tags and frontmatter tags into a deduplicated list.

    Tags are normalized without leading '#'.
    """
    inline_matches = parse_inline_tags(text)
    tags: list[str] = [m.tag for m in inline_matches]
    if frontmatter_tags:
        for ft in frontmatter_tags:
            clean = str(ft).strip().lstrip("#")
            if clean:
                tags.append(clean)

    # Deduplicate while preserving insertion order
    seen: set[str] = set()
    result: list[str] = []
    for t in tags:
        lower = t.lower()
        if lower not in seen:
            seen.add(lower)
            result.append(t)
    return result


def extract_title_from_markdown(content: str, fallback: str = "Untitled") -> str:
    """Extract the first H1 heading from markdown text outside code fences, or return fallback."""
    masked = mask_code_spans(content)
    match = re.search(r"^#[ \t]+([^\r\n#]+)", masked, re.MULTILINE)
    if match:
        title = match.group(1).strip()
        if title:
            return title
    return fallback


class WikilinkResolver:
    """
    Resolves wikilink targets to relative note paths inside an Obsidian vault.

    Handles exact matches, subfolder prefixes, basename fallbacks, frontmatter aliases,
    case-insensitivity, and missing/unresolved targets.
    """

    def __init__(
        self,
        vault_files: Sequence[str] | None = None,
        aliases_map: dict[str, str] | None = None,
    ) -> None:
        self.exact_paths: set[str] = set()
        self.lower_paths: dict[str, str] = {}
        self.stem_map: dict[str, list[str]] = {}
        self.lower_stem_map: dict[str, list[str]] = {}
        self.aliases: dict[str, str] = {}

        if vault_files:
            self.set_vault_files(vault_files)
        if aliases_map:
            self.set_aliases(aliases_map)

    def set_vault_files(self, vault_files: Sequence[str]) -> None:
        """Index vault files for rapid O(1) resolution lookups."""
        self.exact_paths.clear()
        self.lower_paths.clear()
        self.stem_map.clear()
        self.lower_stem_map.clear()

        for raw_path in vault_files:
            norm = _normalize_path(raw_path)
            self.exact_paths.add(norm)
            self.lower_paths[norm.lower()] = norm

            stem = Path(norm).stem
            name = Path(norm).name

            self.stem_map.setdefault(stem, []).append(norm)
            self.stem_map.setdefault(name, []).append(norm)
            self.lower_stem_map.setdefault(stem.lower(), []).append(norm)
            self.lower_stem_map.setdefault(name.lower(), []).append(norm)

    def set_aliases(self, aliases_map: dict[str, str]) -> None:
        """Register alias-to-path mappings for note resolution."""
        for alias, target_path in aliases_map.items():
            clean_alias = alias.strip().lower()
            if clean_alias:
                self.aliases[clean_alias] = _normalize_path(target_path)

    def resolve(
        self,
        target: str,
        source_path: str | None = None,
    ) -> tuple[str, bool]:
        """
        Resolve a wikilink target to a relative note path in the vault.

        Returns:
            Tuple of (resolved_path, is_resolved_boolean).
        """
        target_base, _, _ = target.partition("#")
        target_base = target_base.strip()

        # Same-note section reference e.g. [[#Heading]]
        if not target_base:
            if source_path:
                return _normalize_path(source_path), True
            return "", False

        norm_target = _normalize_path(target_base)

        if norm_target.lower().endswith(".md"):
            with_md = norm_target
            without_md = norm_target[:-3]
        else:
            with_md = f"{norm_target}.md"
            without_md = norm_target

        # 1. Exact path match in vault
        if with_md in self.exact_paths:
            return with_md, True
        if norm_target in self.exact_paths:
            return norm_target, True

        # 2. Relative to current note's folder
        if source_path:
            parent_dir = (
                str(Path(_normalize_path(source_path)).parent).replace("\\", "/").strip("./")
            )
            if parent_dir and parent_dir != ".":
                rel_with_md = f"{parent_dir}/{with_md}"
                if rel_with_md in self.exact_paths:
                    return rel_with_md, True
                rel_target = f"{parent_dir}/{norm_target}"
                if rel_target in self.exact_paths:
                    return rel_target, True

        # 3. Basename match across all vault files
        stem = Path(without_md).name
        if stem in self.stem_map:
            return self.stem_map[stem][0], True
        if with_md in self.stem_map:
            return self.stem_map[with_md][0], True

        # 4. Frontmatter alias match
        if without_md.lower() in self.aliases:
            return self.aliases[without_md.lower()], True
        if target_base.lower() in self.aliases:
            return self.aliases[target_base.lower()], True

        # 5. Case-insensitive path match
        if with_md.lower() in self.lower_paths:
            return self.lower_paths[with_md.lower()], True
        if norm_target.lower() in self.lower_paths:
            return self.lower_paths[norm_target.lower()], True

        # 6. Case-insensitive relative to source directory
        if source_path:
            parent_dir = (
                str(Path(_normalize_path(source_path)).parent).replace("\\", "/").strip("./")
            )
            if parent_dir and parent_dir != ".":
                rel_lower = f"{parent_dir}/{with_md}".lower()
                if rel_lower in self.lower_paths:
                    return self.lower_paths[rel_lower], True

        # 7. Case-insensitive basename match
        if stem.lower() in self.lower_stem_map:
            return self.lower_stem_map[stem.lower()][0], True
        name = Path(with_md).name
        if name.lower() in self.lower_stem_map:
            return self.lower_stem_map[name.lower()][0], True

        # 8. Unresolved / missing note fallback: normalize with .md extension
        return with_md, False


def resolve_wikilink(
    target: str,
    source_path: str | None = None,
    vault_files: Sequence[str] | None = None,
    aliases_map: dict[str, str] | None = None,
) -> tuple[str, bool]:
    """
    Convenience function to resolve a single wikilink target without
    creating a resolver instance.
    """
    resolver = WikilinkResolver(vault_files=vault_files, aliases_map=aliases_map)
    return resolver.resolve(target, source_path=source_path)


class GraphBuilder:
    """
    Ingestion builder connecting markdown parsing and link resolution
    to SQLite graph synchronization.
    """

    def __init__(
        self,
        graph_store: SQLiteGraphStore | None = None,
        vault_files: Sequence[str] | None = None,
        aliases_map: dict[str, str] | None = None,
    ) -> None:
        self.graph_store = graph_store
        self.resolver = WikilinkResolver(vault_files=vault_files, aliases_map=aliases_map)

    def set_vault_index(
        self,
        vault_files: Sequence[str],
        aliases_map: dict[str, str] | None = None,
    ) -> None:
        """Update vault file listing and alias mapping for link resolution."""
        self.resolver.set_vault_files(vault_files)
        if aliases_map is not None:
            self.resolver.set_aliases(aliases_map)

    def extract_links_and_tags(
        self,
        content: str,
        source_path: str | None = None,
    ) -> tuple[NoteMetadata, list[ResolvedLink], list[str]]:
        """
        Parse frontmatter, wikilinks, and tags from raw note markdown content.

        Returns:
            Tuple of (NoteMetadata, list of ResolvedLink, list of all deduplicated tags).
        """
        from synapse.indexer.frontmatter import parse_frontmatter

        metadata, body = parse_frontmatter(content)
        wikilinks = parse_wikilinks(body)

        resolved_links: list[ResolvedLink] = []

        for match in wikilinks:
            target_path, is_resolved = self.resolver.resolve(match.target, source_path=source_path)
            resolved_links.append(
                ResolvedLink(
                    target_path=target_path,
                    original_target=match.target,
                    anchor=match.anchor,
                    alias=match.alias,
                    context_snippet=match.context_snippet,
                    is_resolved=is_resolved,
                    is_embed=match.is_embed,
                )
            )

        all_tags = parse_tags(body, frontmatter_tags=metadata.tags)
        return metadata, resolved_links, all_tags

    def build_note(
        self,
        note_path: str,
        content: str,
        mtime: float | None = None,
        store: SQLiteGraphStore | None = None,
    ) -> GraphNode:
        """
        Parse note, resolve relations, and atomically synchronize to graph store.

        Args:
            note_path: Relative note path in vault.
            content: Raw markdown text content.
            mtime: File modification timestamp.
            store: Target graph store (defaults to self.graph_store).
        """
        target_store = store or self.graph_store
        if target_store is None:
            raise ValueError("No SQLiteGraphStore provided for build_note.")

        metadata, resolved_links, all_tags = self.extract_links_and_tags(
            content, source_path=note_path
        )

        title = metadata.title
        if not title:
            title = extract_title_from_markdown(content, fallback=Path(note_path).stem)

        edges: list[GraphEdge] = []
        for rl in resolved_links:
            edges.append(
                GraphEdge(
                    source_id=_normalize_path(note_path),
                    target_id=rl.target_path,
                    type="wikilink",
                    weight=1.0,
                    context_snippet=rl.context_snippet,
                )
            )

        norm_source_id = _normalize_path(note_path)
        superseded_targets: list[str] = []

        if metadata.supersedes:
            raw_targets = (
                metadata.supersedes
                if isinstance(metadata.supersedes, (list, tuple))
                else [str(metadata.supersedes)]
            )
            for raw_target in raw_targets:
                clean_target = str(raw_target).strip()
                clean_target = re.sub(r"^\[\[(.*?)\]\]$", r"\1", clean_target).strip().strip("'\"")
                if not clean_target:
                    continue

                # Resolve target through WikilinkResolver
                resolved_target_path, is_resolved = self.resolver.resolve(
                    clean_target, source_path=note_path
                )

                if target_store.get_node(resolved_target_path) is not None:
                    target_id = resolved_target_path
                elif target_store.get_node(clean_target) is not None:
                    target_id = clean_target
                else:
                    target_id = resolved_target_path if is_resolved else clean_target

                norm_target_id = _normalize_path(target_id)
                superseded_targets.append(norm_target_id)

                # Record directed edge in SQLite: 'supersedes' from new note to earlier note
                edges.append(
                    GraphEdge(
                        source_id=norm_source_id,
                        target_id=norm_target_id,
                        type="supersedes",
                        weight=1.0,
                        context_snippet=f"supersedes: {clean_target}",
                    )
                )

        target_store.sync_note_graph(
            note_path=note_path,
            title=title,
            mtime=mtime,
            status=metadata.status,
            superseded_by=metadata.superseded_by,
            frontmatter=metadata.model_dump(),
            links=edges,
            tags=all_tags,
        )

        # Automatically update earlier note's metadata in SQLite nodes table
        new_note_identifier = metadata.id or norm_source_id
        for target_id in superseded_targets:
            target_store.mark_superseded(target_id, new_note_identifier)

        node_status = metadata.status
        node_superseded_by = metadata.superseded_by
        synced_node = target_store.get_node(norm_source_id)
        if synced_node is not None:
            node_status = synced_node.status
            node_superseded_by = synced_node.superseded_by

        return GraphNode(
            id=norm_source_id,
            title=title,
            path=norm_source_id,
            mtime=mtime or 0.0,
            status=node_status,
            superseded_by=node_superseded_by,
            tags=all_tags,
            frontmatter=metadata.model_dump(),
            node_type="note",
        )

    def remove_note(
        self,
        note_path: str,
        store: SQLiteGraphStore | None = None,
    ) -> None:
        """Remove a note and its edges from the graph store."""
        target_store = store or self.graph_store
        if target_store is None:
            raise ValueError("No SQLiteGraphStore provided for remove_note.")
        target_store.remove_note_graph(note_path)
