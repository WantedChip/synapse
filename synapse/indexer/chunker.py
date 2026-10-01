"""Header-aware Markdown chunker respecting heading hierarchies and token boundaries."""

from __future__ import annotations

import re
from dataclasses import dataclass

from synapse.indexer.frontmatter import parse_frontmatter
from synapse.models import MarkdownChunk, NoteMetadata

# Heading pattern matching standard markdown headings (# to ######)
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.*?)(?:\s+#+)?$")

# List item marker pattern
LIST_ITEM_PATTERN = re.compile(r"^\s*(?:[-*+]|\d+[.)])(?:\s+\[[ xX]\])?\s+")

# Table separator pattern
TABLE_SEPARATOR_PATTERN = re.compile(r"^\s*\|?\s*:?-+:?\s*\|")


def count_tokens(text: str) -> int:
    """Estimate token count for a given text using whitespace, words, and punctuation.

    Approximates BPE tokenizers (~4 characters per token or word/punctuation units).
    """
    if not text or not text.strip():
        return 0
    tokens = re.findall(r"\w+|[^\w\s]", text)
    char_estimate = (len(text) + 3) // 4
    return max(len(tokens), char_estimate)


@dataclass
class _ChunkUnit:
    """An atomic or sentence-level unit of text within a section."""

    text: str
    tokens: int
    is_atomic: bool = False
    paragraph_id: int = 0
    start_line: int | None = None
    end_line: int | None = None


@dataclass
class _Section:
    """A logical markdown section bounded by heading hierarchy."""

    level: int
    title: str | None
    header_path: str | None
    lines: list[tuple[int, str]]  # list of (line_number, line_text)


def _split_long_text(text: str, max_tokens: int) -> list[str]:
    """Split a single long unbroken string or sentence into segments under max_tokens."""
    words = text.split()
    if not words:
        return [text]

    chunks: list[str] = []
    curr_words: list[str] = []
    curr_tokens = 0

    for w in words:
        wtok = count_tokens(w)
        if curr_words and curr_tokens + wtok > max_tokens:
            chunks.append(" ".join(curr_words))
            curr_words = [w]
            curr_tokens = wtok
        else:
            curr_words.append(w)
            curr_tokens += wtok

    if curr_words:
        chunks.append(" ".join(curr_words))

    # Guard against words longer than max_tokens (e.g. unbroken base64)
    final_chunks: list[str] = []
    for chunk in chunks:
        if count_tokens(chunk) > max_tokens:
            chars_per_chunk = max(4, max_tokens * 3)
            for i in range(0, len(chunk), chars_per_chunk):
                final_chunks.append(chunk[i : i + chars_per_chunk])
        else:
            final_chunks.append(chunk)

    return final_chunks


def _split_large_code_block(lines: list[str], max_tokens: int) -> list[str]:
    """Split an oversized fenced code block into smaller valid fenced code blocks."""
    if not lines:
        return []

    first_line = lines[0].strip()
    fence_marker = "```"
    if first_line.startswith("~~~"):
        fence_marker = "~~~"
    lang = first_line.lstrip("`~").strip()

    inner_lines = (
        lines[1:-1] if len(lines) >= 2 and lines[-1].strip().startswith(fence_marker) else lines[1:]
    )

    sub_blocks: list[str] = []
    curr_lines: list[str] = []
    overhead = count_tokens(f"{fence_marker}{lang}\n{fence_marker}")
    curr_tokens = overhead

    for line in inner_lines:
        ltok = count_tokens(line)
        if curr_lines and curr_tokens + ltok > max_tokens:
            sub_block_text = f"{fence_marker}{lang}\n" + "\n".join(curr_lines) + f"\n{fence_marker}"
            sub_blocks.append(sub_block_text)
            curr_lines = [line]
            curr_tokens = overhead + ltok
        else:
            curr_lines.append(line)
            curr_tokens += ltok

    if curr_lines:
        sub_block_text = f"{fence_marker}{lang}\n" + "\n".join(curr_lines) + f"\n{fence_marker}"
        sub_blocks.append(sub_block_text)

    return sub_blocks if sub_blocks else ["\n".join(lines)]


def _split_large_table(lines: list[str], max_tokens: int) -> list[str]:
    """Split an oversized markdown table into smaller tables, repeating the header."""
    if len(lines) <= 2:
        return ["\n".join(lines)]

    header_rows = lines[:2]
    header_text = "\n".join(header_rows)
    header_tokens = count_tokens(header_text)
    data_rows = lines[2:]

    sub_tables: list[str] = []
    curr_rows: list[str] = []
    curr_tokens = header_tokens

    for row in data_rows:
        rtok = count_tokens(row)
        if curr_rows and curr_tokens + rtok > max_tokens:
            sub_table_text = header_text + "\n" + "\n".join(curr_rows)
            sub_tables.append(sub_table_text)
            curr_rows = [row]
            curr_tokens = header_tokens + rtok
        else:
            curr_rows.append(row)
            curr_tokens += rtok

    if curr_rows:
        sub_table_text = header_text + "\n" + "\n".join(curr_rows)
        sub_tables.append(sub_table_text)

    return sub_tables if sub_tables else ["\n".join(lines)]


def _split_large_list(lines: list[str], max_tokens: int) -> list[str]:
    """Split an oversized list into smaller sub-lists without breaking items where feasible."""
    sub_lists: list[str] = []
    curr_lines: list[str] = []
    curr_tokens = 0

    for line in lines:
        ltok = count_tokens(line)
        if curr_lines and curr_tokens + ltok > max_tokens and LIST_ITEM_PATTERN.match(line):
            sub_lists.append("\n".join(curr_lines))
            curr_lines = [line]
            curr_tokens = ltok
        else:
            curr_lines.append(line)
            curr_tokens += ltok

    if curr_lines:
        sub_lists.append("\n".join(curr_lines))

    return sub_lists if sub_lists else ["\n".join(lines)]


def _parse_section_into_units(
    lines_with_nums: list[tuple[int, str]], max_tokens: int
) -> list[list[_ChunkUnit]]:
    """Parse a section's lines into structural units (paragraphs, code, tables, lists)."""
    units: list[_ChunkUnit] = []
    n = len(lines_with_nums)
    i = 0
    paragraph_counter = 0

    while i < n:
        line_num, line = lines_with_nums[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # 1. Heading line at the start of section
        if i == 0 and HEADING_PATTERN.match(stripped):
            units.append(
                _ChunkUnit(
                    text=line,
                    tokens=count_tokens(line),
                    is_atomic=True,
                    paragraph_id=paragraph_counter,
                    start_line=line_num,
                    end_line=line_num,
                )
            )
            paragraph_counter += 1
            i += 1
            continue

        # 2. Code Block
        if stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
            code_lines = [line]
            start_l = line_num
            end_l = line_num
            i += 1
            while i < n:
                end_l, curr_l = lines_with_nums[i]
                code_lines.append(curr_l)
                i += 1
                if curr_l.strip().startswith(fence):
                    break

            code_text = "\n".join(code_lines)
            if count_tokens(code_text) > max_tokens:
                sub_blocks = _split_large_code_block(code_lines, max_tokens)
                for sb in sub_blocks:
                    units.append(
                        _ChunkUnit(
                            text=sb,
                            tokens=count_tokens(sb),
                            is_atomic=True,
                            paragraph_id=paragraph_counter,
                            start_line=start_l,
                            end_line=end_l,
                        )
                    )
            else:
                units.append(
                    _ChunkUnit(
                        text=code_text,
                        tokens=count_tokens(code_text),
                        is_atomic=True,
                        paragraph_id=paragraph_counter,
                        start_line=start_l,
                        end_line=end_l,
                    )
                )
            paragraph_counter += 1
            continue

        # 3. Table
        if (
            "|" in stripped
            and i + 1 < n
            and TABLE_SEPARATOR_PATTERN.match(lines_with_nums[i + 1][1])
        ):
            table_lines = [line]
            start_l = line_num
            end_l = line_num
            i += 1
            while i < n and "|" in lines_with_nums[i][1]:
                end_l, curr_l = lines_with_nums[i]
                table_lines.append(curr_l)
                i += 1

            table_text = "\n".join(table_lines)
            if count_tokens(table_text) > max_tokens:
                sub_tables = _split_large_table(table_lines, max_tokens)
                for st in sub_tables:
                    units.append(
                        _ChunkUnit(
                            text=st,
                            tokens=count_tokens(st),
                            is_atomic=True,
                            paragraph_id=paragraph_counter,
                            start_line=start_l,
                            end_line=end_l,
                        )
                    )
            else:
                units.append(
                    _ChunkUnit(
                        text=table_text,
                        tokens=count_tokens(table_text),
                        is_atomic=True,
                        paragraph_id=paragraph_counter,
                        start_line=start_l,
                        end_line=end_l,
                    )
                )
            paragraph_counter += 1
            continue

        # 4. List
        if LIST_ITEM_PATTERN.match(line):
            list_lines = [line]
            start_l = line_num
            end_l = line_num
            i += 1
            while i < n:
                next_l_num, next_l = lines_with_nums[i]
                if not next_l.strip():
                    if i + 1 < n and (
                        LIST_ITEM_PATTERN.match(lines_with_nums[i + 1][1])
                        or lines_with_nums[i + 1][1].startswith(("  ", "\t"))
                    ):
                        list_lines.append(next_l)
                        end_l = next_l_num
                        i += 1
                        continue
                    else:
                        break

                if LIST_ITEM_PATTERN.match(next_l) or next_l.startswith(("  ", "\t")):
                    list_lines.append(next_l)
                    end_l = next_l_num
                    i += 1
                else:
                    break

            list_text = "\n".join(list_lines)
            if count_tokens(list_text) > max_tokens:
                sub_lists = _split_large_list(list_lines, max_tokens)
                for sl in sub_lists:
                    units.append(
                        _ChunkUnit(
                            text=sl,
                            tokens=count_tokens(sl),
                            is_atomic=True,
                            paragraph_id=paragraph_counter,
                            start_line=start_l,
                            end_line=end_l,
                        )
                    )
            else:
                units.append(
                    _ChunkUnit(
                        text=list_text,
                        tokens=count_tokens(list_text),
                        is_atomic=True,
                        paragraph_id=paragraph_counter,
                        start_line=start_l,
                        end_line=end_l,
                    )
                )
            paragraph_counter += 1
            continue

        # 5. Regular text paragraph
        para_lines = [line]
        start_l = line_num
        end_l = line_num
        i += 1
        while i < n:
            next_l_num, next_l = lines_with_nums[i]
            if not next_l.strip():
                break
            if next_l.strip().startswith(("```", "~~~")):
                break
            if (
                "|" in next_l
                and i + 1 < n
                and TABLE_SEPARATOR_PATTERN.match(lines_with_nums[i + 1][1])
            ):
                break
            if LIST_ITEM_PATTERN.match(next_l):
                break
            para_lines.append(next_l)
            end_l = next_l_num
            i += 1

        para_text = " ".join(line.strip() for line in para_lines if line.strip())
        raw_sentences = re.split(r"(?<=[.!?])\s+", para_text)
        sentences: list[str] = [s.strip() for s in raw_sentences if s.strip()]
        if not sentences and para_text.strip():
            sentences = [para_text.strip()]

        for sent in sentences:
            if count_tokens(sent) > max_tokens:
                sub_sentences = _split_long_text(sent, max_tokens)
                for sub_s in sub_sentences:
                    units.append(
                        _ChunkUnit(
                            text=sub_s,
                            tokens=count_tokens(sub_s),
                            is_atomic=False,
                            paragraph_id=paragraph_counter,
                            start_line=start_l,
                            end_line=end_l,
                        )
                    )
            else:
                units.append(
                    _ChunkUnit(
                        text=sent,
                        tokens=count_tokens(sent),
                        is_atomic=False,
                        paragraph_id=paragraph_counter,
                        start_line=start_l,
                        end_line=end_l,
                    )
                )
        paragraph_counter += 1

    return [units]


def _join_units(chunk_units: list[_ChunkUnit]) -> str:
    """Join a list of chunk units into coherent markdown text."""
    content_parts: list[str] = []
    for idx, u in enumerate(chunk_units):
        if idx == 0:
            content_parts.append(u.text)
        else:
            prev = chunk_units[idx - 1]
            if prev.is_atomic or u.is_atomic or prev.paragraph_id != u.paragraph_id:
                content_parts.append("\n\n" + u.text)
            else:
                content_parts.append(" " + u.text)
    return "".join(content_parts).strip()


class MarkdownChunker:
    """Header-aware Markdown chunker respecting heading hierarchies and token boundaries."""

    def __init__(
        self,
        max_tokens: int = 512,
        overlap_tokens: int = 50,
    ) -> None:
        self.max_tokens = max(10, max_tokens)
        self.overlap_tokens = max(0, min(overlap_tokens, self.max_tokens // 2))

    def _extract_sections(
        self,
        body: str,
        line_offset: int,
    ) -> list[_Section]:
        """Walk markdown lines and partition into sections based on heading hierarchy."""
        sections: list[_Section] = []
        heading_stack: list[tuple[int, str]] = []
        current_lines: list[tuple[int, str]] = []
        current_level = 0
        current_title: str | None = None
        current_header_path: str | None = None
        in_code_fence: str | None = None

        lines = body.splitlines()

        for idx, line in enumerate(lines):
            line_num = idx + 1 + line_offset
            stripped = line.strip()

            # Track code block fences
            if stripped.startswith(("```", "~~~")):
                fence = stripped[:3]
                if in_code_fence is None:
                    in_code_fence = fence
                elif in_code_fence == fence:
                    in_code_fence = None
                current_lines.append((line_num, line))
                continue

            # Heading detected outside code block
            if in_code_fence is None and HEADING_PATTERN.match(stripped):
                m = HEADING_PATTERN.match(stripped)
                assert m is not None
                level = len(m.group(1))
                title = m.group(2).strip()

                # Save prior section if it contains content
                if any(ln[1].strip() for ln in current_lines):
                    sections.append(
                        _Section(
                            level=current_level,
                            title=current_title,
                            header_path=current_header_path,
                            lines=current_lines,
                        )
                    )

                # Update heading hierarchy stack
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current_header_path = " > ".join(t for _, t in heading_stack)
                current_level = level
                current_title = title
                current_lines = [(line_num, line)]
            else:
                current_lines.append((line_num, line))

        # Append final section
        if any(ln[1].strip() for ln in current_lines):
            sections.append(
                _Section(
                    level=current_level,
                    title=current_title,
                    header_path=current_header_path,
                    lines=current_lines,
                )
            )

        return sections

    def _chunk_units_with_sliding_window(
        self,
        units: list[_ChunkUnit],
        header_path: str | None,
        note_path: str,
        start_chunk_index: int,
        metadata: NoteMetadata | None,
    ) -> list[MarkdownChunk]:
        """Apply sliding window with overlap across structural units within a section."""
        chunks: list[MarkdownChunk] = []
        n = len(units)
        start = 0
        chunk_idx = start_chunk_index

        while start < n:
            chunk_units = [units[start]]
            end = start + 1
            while end < n:
                candidate = chunk_units + [units[end]]
                cand_text = _join_units(candidate)
                if count_tokens(cand_text) > self.max_tokens:
                    break
                chunk_units = candidate
                end += 1

            chunk_text = _join_units(chunk_units)
            c_start_line = chunk_units[0].start_line
            c_end_line = chunk_units[-1].end_line
            c_tokens = count_tokens(chunk_text)

            cid = f"{note_path}#{chunk_idx}" if note_path else f"chunk#{chunk_idx}"
            frontmatter_tags = metadata.tags if metadata else []
            status = metadata.status if metadata else "draft"

            chunk = MarkdownChunk(
                id=cid,
                note_path=note_path,
                chunk_index=chunk_idx,
                content=chunk_text,
                header=header_path,
                token_count=c_tokens,
                start_line=c_start_line,
                end_line=c_end_line,
                metadata={
                    "note_path": note_path,
                    "chunk_index": chunk_idx,
                    "header_path": header_path,
                    "token_count": c_tokens,
                    "frontmatter_tags": frontmatter_tags,
                    "status": status,
                },
            )
            chunks.append(chunk)
            chunk_idx += 1

            if end >= n:
                break

            # Calculate overlap backwards from end - 1
            j = end - 1
            overlap_units: list[_ChunkUnit] = []
            overlap_start = end

            while j >= start:
                unit = units[j]
                if unit.is_atomic and unit.tokens > self.overlap_tokens:
                    break
                cand_overlap = [unit] + overlap_units
                cand_text = _join_units(cand_overlap)
                if count_tokens(cand_text) > self.overlap_tokens and overlap_start < end:
                    break
                overlap_units = cand_overlap
                overlap_start = j
                j -= 1

            if overlap_start <= start:
                overlap_start = start + 1

            start = overlap_start

        return chunks

    def chunk(
        self,
        content: str,
        note_path: str = "",
        metadata: NoteMetadata | None = None,
    ) -> list[MarkdownChunk]:
        """Chunk markdown content into MarkdownChunk instances with header and token boundaries."""
        if not content or not content.strip():
            return []

        parsed_meta, body = parse_frontmatter(content)
        if metadata is None:
            metadata = parsed_meta

        if not body.strip():
            return []

        # Calculate line offset from frontmatter
        offset_chars = content.find(body)
        line_offset = content[:offset_chars].count("\n") if offset_chars != -1 else 0

        sections = self._extract_sections(body, line_offset)
        if not sections:
            return []

        all_chunks: list[MarkdownChunk] = []
        chunk_index = 0

        for section in sections:
            section_text = "\n".join(ln[1] for ln in section.lines).strip()
            if not section_text:
                continue

            sec_tokens = count_tokens(section_text)
            start_line = section.lines[0][0]
            end_line = section.lines[-1][0]

            # If section fits within max_tokens, emit as a single atomic chunk
            if sec_tokens <= self.max_tokens:
                cid = f"{note_path}#{chunk_index}" if note_path else f"chunk#{chunk_index}"
                frontmatter_tags = metadata.tags if metadata else []
                status = metadata.status if metadata else "draft"

                chunk = MarkdownChunk(
                    id=cid,
                    note_path=note_path,
                    chunk_index=chunk_index,
                    content=section_text,
                    header=section.header_path,
                    token_count=sec_tokens,
                    start_line=start_line,
                    end_line=end_line,
                    metadata={
                        "note_path": note_path,
                        "chunk_index": chunk_index,
                        "header_path": section.header_path,
                        "token_count": sec_tokens,
                        "frontmatter_tags": frontmatter_tags,
                        "status": status,
                    },
                )
                all_chunks.append(chunk)
                chunk_index += 1
            else:
                # Section exceeds limit: parse into units and apply sliding window with overlap
                unit_groups = _parse_section_into_units(section.lines, self.max_tokens)
                units = [u for group in unit_groups for u in group]
                sub_chunks = self._chunk_units_with_sliding_window(
                    units=units,
                    header_path=section.header_path,
                    note_path=note_path,
                    start_chunk_index=chunk_index,
                    metadata=metadata,
                )
                all_chunks.extend(sub_chunks)
                chunk_index += len(sub_chunks)

        return all_chunks


def chunk_markdown(
    content: str,
    note_path: str = "",
    max_tokens: int = 512,
    overlap_tokens: int = 50,
    metadata: NoteMetadata | None = None,
) -> list[MarkdownChunk]:
    """Convenience function to chunk markdown content using MarkdownChunker."""
    return MarkdownChunker(max_tokens=max_tokens, overlap_tokens=overlap_tokens).chunk(
        content=content,
        note_path=note_path,
        metadata=metadata,
    )
