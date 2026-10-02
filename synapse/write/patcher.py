"""
Dual-mode patch engine for Synapse.

Provides unified diff application, fuzzy search/replace block application,
strict-to-fuzzy dispatching, and diff generation utilities.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any


class PatchError(Exception):
    """Base exception for all patch-related errors in Synapse."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class PatchFormatError(PatchError):
    """Raised when patch syntax or format is invalid or cannot be parsed."""

    def __init__(self, message: str, details: str | None = None) -> None:
        super().__init__(message)
        self.details = details


class PatchApplicationError(PatchError):
    """Raised when a patch cannot be applied to the target text."""

    def __init__(
        self,
        message: str,
        hunk_index: int | None = None,
        block_index: int | None = None,
        details: str | None = None,
    ) -> None:
        super().__init__(message)
        self.hunk_index = hunk_index
        self.block_index = block_index
        self.details = details


class AmbiguousMatchError(PatchApplicationError):
    """Raised when target search text matches multiple locations ambiguously."""

    def __init__(
        self,
        message: str,
        matches: list[int] | None = None,
        search_preview: str | None = None,
        hunk_index: int | None = None,
        block_index: int | None = None,
        details: str | None = None,
    ) -> None:
        super().__init__(
            message,
            hunk_index=hunk_index,
            block_index=block_index,
            details=details,
        )
        self.matches = matches or []
        self.search_preview = search_preview


class TargetNotFoundError(PatchApplicationError):
    """Raised when target search text or hunk cannot be found in the target document."""

    def __init__(
        self,
        message: str,
        search_preview: str | None = None,
        hunk_index: int | None = None,
        block_index: int | None = None,
        details: str | None = None,
    ) -> None:
        super().__init__(
            message,
            hunk_index=hunk_index,
            block_index=block_index,
            details=details,
        )
        self.search_preview = search_preview


@dataclass
class DiffHunk:
    """Represents a parsed unified diff hunk."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[tuple[str, str]]  # (op, line_content) where op in (' ', '-', '+')
    no_newline_old: bool = False
    no_newline_new: bool = False


HUNK_HEADER_PATTERN = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@(?:[ \t]+(.*))?$"
)

SEARCH_MARKER = re.compile(r"^[ \t]*<{7}\s*SEARCH\b", re.IGNORECASE)
SEPARATOR_MARKER = re.compile(r"^[ \t]*={7,}[ \t]*$")
REPLACE_MARKER = re.compile(r"^[ \t]*>{7}\s*REPLACE\b", re.IGNORECASE)


def parse_unified_diff(diff_text: str) -> list[DiffHunk]:
    """
    Parse a unified diff string into a list of structured DiffHunk instances.

    Handles standard unified diff headers ('---', '+++', '@@'), git metadata headers,
    and trailing newline markers ('\\ No newline at end of file').
    """
    hunks: list[DiffHunk] = []
    current_hunk: DiffHunk | None = None
    current_lines: list[tuple[str, str]] = []
    no_newline_old = False
    no_newline_new = False

    lines = diff_text.splitlines()

    for line in lines:
        if line.startswith("@@"):
            m = HUNK_HEADER_PATTERN.match(line)
            if not m:
                raise PatchFormatError(f"Malformed unified diff hunk header: {line}")

            if current_hunk is not None:
                current_hunk.lines = current_lines
                current_hunk.no_newline_old = no_newline_old
                current_hunk.no_newline_new = no_newline_new
                hunks.append(current_hunk)

            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1

            current_hunk = DiffHunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                lines=[],
            )
            current_lines = []
            no_newline_old = False
            no_newline_new = False
            continue

        if current_hunk is not None:
            if line.startswith(r"\ No newline"):
                if current_lines:
                    last_op = current_lines[-1][0]
                    if last_op == "-":
                        no_newline_old = True
                    elif last_op == "+":
                        no_newline_new = True
                    elif last_op == " ":
                        no_newline_old = True
                        no_newline_new = True
                continue

            if line.startswith("+"):
                current_lines.append(("+", line[1:]))
            elif line.startswith("-"):
                current_lines.append(("-", line[1:]))
            elif line.startswith(" "):
                current_lines.append((" ", line[1:]))
            elif line == "":
                # LLM or diff blank context line without leading space
                current_lines.append((" ", ""))
            else:
                # Line does not start with +, -, space, or \
                # Check if current hunk has already collected all expected lines
                c_old = sum(1 for op, _ in current_lines if op in (" ", "-"))
                c_new = sum(1 for op, _ in current_lines if op in (" ", "+"))
                if c_old >= current_hunk.old_count and c_new >= current_hunk.new_count:
                    # Current hunk complete; outside line
                    current_hunk.lines = current_lines
                    current_hunk.no_newline_old = no_newline_old
                    current_hunk.no_newline_new = no_newline_new
                    hunks.append(current_hunk)
                    current_hunk = None
                    current_lines = []
                else:
                    # Treat as unindented context line from LLM
                    current_lines.append((" ", line))

    if current_hunk is not None:
        current_hunk.lines = current_lines
        current_hunk.no_newline_old = no_newline_old
        current_hunk.no_newline_new = no_newline_new
        hunks.append(current_hunk)

    return hunks


def apply_unified_diff(original_text: str, diff_text: str) -> str:
    """
    Apply a unified diff string sequentially against original file text.

    Supports multi-hunk diffs, line drift resolution, and whitespace-resilient matching.
    """
    hunks = parse_unified_diff(diff_text)
    if not hunks:
        if not diff_text.strip():
            return original_text
        if any(line.startswith(("--- ", "+++ ", "diff --git ")) for line in diff_text.splitlines()):
            return original_text
        raise PatchFormatError("No unified diff hunks found in patch")

    lines = original_text.splitlines()
    has_trailing_nl = original_text.endswith("\n") or original_text.endswith("\r\n")
    line_ending = "\r\n" if "\r\n" in original_text else "\n"
    current_offset = 0

    for hunk_idx, hunk in enumerate(hunks, start=1):
        expected_old = [text for op, text in hunk.lines if op in (" ", "-")]
        replacement_new = [text for op, text in hunk.lines if op in (" ", "+")]

        # Pure insertion (e.g. empty original file or addition at line)
        if not expected_old:
            target_idx = max(0, min(len(lines), hunk.old_start + current_offset))
            lines[target_idx:target_idx] = replacement_new
            current_offset += len(replacement_new)
            if hunk_idx == len(hunks):
                if hunk.no_newline_new:
                    has_trailing_nl = False
                elif not original_text and not hunk.no_newline_new:
                    has_trailing_nl = True
            continue

        n_lines = len(expected_old)
        target_idx = max(0, min(len(lines), hunk.old_start - 1 + current_offset))

        # 1. Exact match at target_idx
        if (
            target_idx + n_lines <= len(lines)
            and lines[target_idx : target_idx + n_lines] == expected_old
        ):
            match_idx = target_idx
        else:
            # 2. Search anywhere in lines for exact match (line drift)
            exact_matches = [
                i for i in range(len(lines) - n_lines + 1) if lines[i : i + n_lines] == expected_old
            ]
            if exact_matches:
                best = min(exact_matches, key=lambda idx: abs(idx - target_idx))
                distances = [abs(idx - target_idx) for idx in exact_matches]
                min_dist = abs(best - target_idx)
                if distances.count(min_dist) > 1:
                    matches_line_nums = [i + 1 for i in exact_matches]
                    raise AmbiguousMatchError(
                        f"Hunk #{hunk_idx} matches multiple locations equidistant to target line "
                        f"{hunk.old_start} (lines: {matches_line_nums}).",
                        matches=matches_line_nums,
                        hunk_index=hunk_idx,
                        search_preview="\n".join(expected_old),
                    )
                match_idx = best
            else:
                # 3. Fuzzy match: trailing whitespace normalization
                norm_old_ws = [line.rstrip() for line in expected_old]
                ws_matches = [
                    i
                    for i in range(len(lines) - n_lines + 1)
                    if [lines[i + j].rstrip() for j in range(n_lines)] == norm_old_ws
                ]
                if ws_matches:
                    best = min(ws_matches, key=lambda idx: abs(idx - target_idx))
                    distances = [abs(idx - target_idx) for idx in ws_matches]
                    min_dist = abs(best - target_idx)
                    if distances.count(min_dist) > 1:
                        matches_line_nums = [i + 1 for i in ws_matches]
                        raise AmbiguousMatchError(
                            f"Hunk #{hunk_idx} matches multiple locations after whitespace "
                            f"normalization (lines: {matches_line_nums}).",
                            matches=matches_line_nums,
                            hunk_index=hunk_idx,
                            search_preview="\n".join(expected_old),
                        )
                    match_idx = best
                else:
                    # 4. Fuzzy match: indentation drift / stripped lines
                    norm_old_strip = [line.strip() for line in expected_old]
                    strip_matches = [
                        i
                        for i in range(len(lines) - n_lines + 1)
                        if [lines[i + j].strip() for j in range(n_lines)] == norm_old_strip
                    ]
                    if strip_matches:
                        best = min(strip_matches, key=lambda idx: abs(idx - target_idx))
                        distances = [abs(idx - target_idx) for idx in strip_matches]
                        min_dist = abs(best - target_idx)
                        if distances.count(min_dist) > 1:
                            matches_line_nums = [i + 1 for i in strip_matches]
                            raise AmbiguousMatchError(
                                f"Hunk #{hunk_idx} matches multiple locations after indentation "
                                f"normalization (lines: {matches_line_nums}).",
                                matches=matches_line_nums,
                                hunk_index=hunk_idx,
                                search_preview="\n".join(expected_old),
                            )
                        match_idx = best
                    else:
                        preview = "\n".join(expected_old)
                        if len(preview) > 300:
                            preview = preview[:300] + "... (truncated)"
                        raise TargetNotFoundError(
                            f"Hunk #{hunk_idx} at line {hunk.old_start} failed to apply: "
                            f"target lines not found in document.\n"
                            f"Expected ({n_lines} lines):\n{preview}\n"
                            f"Document has {len(lines)} lines.",
                            hunk_index=hunk_idx,
                            search_preview="\n".join(expected_old),
                        )

        # Construct replacement lines by preserving original context lines:
        new_slice: list[str] = []
        orig_slice = lines[match_idx : match_idx + n_lines]
        orig_ptr = 0
        for op, text in hunk.lines:
            if op == " ":
                if orig_ptr < len(orig_slice):
                    new_slice.append(orig_slice[orig_ptr])
                    orig_ptr += 1
                else:
                    new_slice.append(text)
            elif op == "-":
                orig_ptr += 1
            elif op == "+":
                new_slice.append(text)

        # Apply replacement
        lines[match_idx : match_idx + n_lines] = new_slice
        current_offset += (len(new_slice) - n_lines) + (match_idx - target_idx)

        # Check trailing newline metadata on the last hunk
        if hunk_idx == len(hunks):
            if hunk.no_newline_new:
                has_trailing_nl = False
            elif hunk.no_newline_old and not hunk.no_newline_new:
                has_trailing_nl = True

    if not lines:
        return ""

    result = line_ending.join(lines)
    if has_trailing_nl:
        result += line_ending
    return result


def parse_search_replace_blocks(patch_text: str) -> list[tuple[str, str]]:
    """
    Parse a search/replace string payload containing one or more blocks:

    <<<<<<< SEARCH
    exact lines
    =======
    replacement lines
    >>>>>>> REPLACE
    """
    blocks: list[tuple[str, str]] = []
    state = "IDLE"  # "IDLE", "SEARCH", "REPLACE"
    search_lines: list[str] = []
    replace_lines: list[str] = []

    for line_no, line in enumerate(patch_text.splitlines(), start=1):
        if state == "IDLE":
            if SEARCH_MARKER.match(line):
                state = "SEARCH"
                search_lines = []
                replace_lines = []
            elif SEPARATOR_MARKER.match(line):
                raise PatchFormatError(
                    f"Line {line_no}: Found separator '=======' without preceding '<<<<<<< SEARCH'"
                )
            elif REPLACE_MARKER.match(line):
                raise PatchFormatError(
                    f"Line {line_no}: Found '>>>>>>> REPLACE' without preceding '<<<<<<< SEARCH'"
                )
        elif state == "SEARCH":
            if SEPARATOR_MARKER.match(line):
                state = "REPLACE"
            elif REPLACE_MARKER.match(line):
                raise PatchFormatError(
                    f"Line {line_no}: Found '>>>>>>> REPLACE' before separator '======='"
                )
            elif SEARCH_MARKER.match(line):
                raise PatchFormatError(
                    f"Line {line_no}: Nested '<<<<<<< SEARCH' marker without closing previous block"
                )
            else:
                search_lines.append(line)

        elif state == "REPLACE":
            if REPLACE_MARKER.match(line):
                blocks.append(("\n".join(search_lines), "\n".join(replace_lines)))
                state = "IDLE"
            elif SEPARATOR_MARKER.match(line):
                raise PatchFormatError(
                    f"Line {line_no}: Multiple '=======' separators in a single block"
                )
            elif SEARCH_MARKER.match(line):
                raise PatchFormatError(
                    f"Line {line_no}: Found '<<<<<<< SEARCH' inside replace block without "
                    f"closing '>>>>>>> REPLACE'"
                )
            else:
                replace_lines.append(line)

    if state != "IDLE":
        missing = "=======" if state == "SEARCH" else ">>>>>>> REPLACE"
        raise PatchFormatError(
            f"Unclosed search/replace block at end of patch: missing '{missing}'"
        )

    if not blocks:
        raise PatchFormatError("No search/replace blocks found in patch text")

    return blocks


def _find_occurrence_line_numbers(text: str, sub: str) -> list[int]:
    """Return 1-based line numbers of all occurrences of substring in text."""
    line_numbers: list[int] = []
    start = 0
    while True:
        pos = text.find(sub, start)
        if pos == -1:
            break
        line_num = text.count("\n", 0, pos) + 1
        line_numbers.append(line_num)
        start = pos + 1
    return line_numbers


def _reassemble_lines(lines: list[str], original_text: str) -> str:
    """Reassemble lines preserving original line endings and trailing newline status."""
    if not lines:
        return ""
    line_sep = "\r\n" if "\r\n" in original_text else "\n"
    has_trailing_nl = original_text.endswith("\n") or original_text.endswith("\r\n")
    result = line_sep.join(lines)
    if has_trailing_nl:
        result += line_sep
    return result


def _adjust_indentation(
    orig_matched: list[str],
    search_lines: list[str],
    replace_lines: list[str],
) -> list[str]:
    """Adjust indentation of replacement lines when indentation drift occurred."""
    if not replace_lines:
        return []

    search_idx = next((i for i, line in enumerate(search_lines) if line.strip()), None)
    if search_idx is None:
        return replace_lines

    orig_line = orig_matched[search_idx]
    search_line = search_lines[search_idx]

    orig_indent = len(orig_line) - len(orig_line.lstrip(" "))
    search_indent = len(search_line) - len(search_line.lstrip(" "))
    indent_delta = orig_indent - search_indent

    if indent_delta == 0:
        return replace_lines

    first_rep = next((line for line in replace_lines if line.strip()), None)
    if first_rep is None:
        return replace_lines

    rep_indent = len(first_rep) - len(first_rep.lstrip(" "))
    # Only shift if replace lines were authored at the same base indent as search
    if rep_indent != search_indent:
        return replace_lines

    adjusted: list[str] = []
    for line in replace_lines:
        if not line.strip():
            adjusted.append("")
        elif indent_delta > 0:
            adjusted.append(" " * indent_delta + line)
        else:
            strip_len = min(abs(indent_delta), len(line) - len(line.lstrip(" ")))
            adjusted.append(line[strip_len:])
    return adjusted


def _apply_single_search_replace(
    current_text: str,
    search_str: str,
    replace_str: str,
    block_idx: int = 1,
) -> str:
    """Apply a single search/replace pair with multi-stage fuzzy fallback."""
    # Special case: empty search and empty text
    if not current_text and not search_str:
        return replace_str

    if not search_str and current_text:
        raise TargetNotFoundError(
            f"Search block (block #{block_idx}) cannot be empty on non-empty text.",
            search_preview="",
            block_index=block_idx,
        )

    # Stage 1: Strict exact match
    cnt = current_text.count(search_str)
    if cnt == 1:
        if not replace_str:
            if current_text.startswith(search_str + "\r\n"):
                return current_text[len(search_str) + 2 :]
            if current_text.startswith(search_str + "\n"):
                return current_text[len(search_str) + 1 :]
            if current_text.endswith("\r\n" + search_str):
                return current_text[: -len(search_str) - 2]
            if current_text.endswith("\n" + search_str):
                return current_text[: -len(search_str) - 1]
            if "\r\n" + search_str + "\r\n" in current_text:
                return current_text.replace("\r\n" + search_str + "\r\n", "\r\n", 1)
            if "\n" + search_str + "\n" in current_text:
                return current_text.replace("\n" + search_str + "\n", "\n", 1)
        return current_text.replace(search_str, replace_str, 1)
    if cnt > 1:
        line_numbers = _find_occurrence_line_numbers(current_text, search_str)
        raise AmbiguousMatchError(
            f"Search block (block #{block_idx}) matches {cnt} locations in target text "
            f"(lines: {line_numbers}). Add more surrounding context to disambiguate.",
            matches=line_numbers,
            search_preview=search_str,
            block_index=block_idx,
        )

    # Stage 2: Line endings normalization (\r\n vs \n)
    orig_norm = current_text.replace("\r\n", "\n")
    search_norm = search_str.replace("\r\n", "\n")
    replace_norm = replace_str.replace("\r\n", "\n")
    cnt_norm = orig_norm.count(search_norm)
    if cnt_norm == 1:
        if not replace_norm:
            if orig_norm.startswith(search_norm + "\n"):
                res = orig_norm[len(search_norm) + 1 :]
            elif orig_norm.endswith("\n" + search_norm):
                res = orig_norm[: -len(search_norm) - 1]
            elif "\n" + search_norm + "\n" in orig_norm:
                res = orig_norm.replace("\n" + search_norm + "\n", "\n", 1)
            else:
                res = orig_norm.replace(search_norm, replace_norm, 1)
        else:
            res = orig_norm.replace(search_norm, replace_norm, 1)

        if "\r\n" in current_text:
            res = res.replace("\n", "\r\n")
        return res

    if cnt_norm > 1:
        line_numbers = _find_occurrence_line_numbers(orig_norm, search_norm)
        raise AmbiguousMatchError(
            f"Search block (block #{block_idx}) matches {cnt_norm} locations after normalizing "
            f"line endings (lines: {line_numbers}).",
            matches=line_numbers,
            search_preview=search_str,
            block_index=block_idx,
        )

    # Stage 3: Trailing whitespace normalization
    orig_lines = current_text.splitlines()
    search_lines = search_str.splitlines()
    replace_lines = replace_str.splitlines()
    n_lines = len(search_lines)

    if len(orig_lines) >= n_lines:
        ws_matches = [
            i
            for i in range(len(orig_lines) - n_lines + 1)
            if all(orig_lines[i + j].rstrip() == search_lines[j].rstrip() for j in range(n_lines))
        ]
        if len(ws_matches) == 1:
            idx = ws_matches[0]
            new_lines = orig_lines[:idx] + replace_lines + orig_lines[idx + n_lines :]
            return _reassemble_lines(new_lines, current_text)
        if len(ws_matches) > 1:
            line_numbers = [i + 1 for i in ws_matches]
            raise AmbiguousMatchError(
                f"Search block (block #{block_idx}) matches {len(ws_matches)} locations after "
                f"trailing whitespace normalization (lines: {line_numbers}).",
                matches=line_numbers,
                search_preview=search_str,
                block_index=block_idx,
            )

    # Stage 4: Indentation drift normalization
    if len(orig_lines) >= n_lines:
        strip_matches = [
            i
            for i in range(len(orig_lines) - n_lines + 1)
            if all(orig_lines[i + j].strip() == search_lines[j].strip() for j in range(n_lines))
        ]
        if len(strip_matches) == 1:
            idx = strip_matches[0]
            adjusted = _adjust_indentation(
                orig_lines[idx : idx + n_lines], search_lines, replace_lines
            )
            new_lines = orig_lines[:idx] + adjusted + orig_lines[idx + n_lines :]
            return _reassemble_lines(new_lines, current_text)
        if len(strip_matches) > 1:
            line_numbers = [i + 1 for i in strip_matches]
            raise AmbiguousMatchError(
                f"Search block (block #{block_idx}) matches {len(strip_matches)} locations after "
                f"indentation normalization (lines: {line_numbers}).",
                matches=line_numbers,
                search_preview=search_str,
                block_index=block_idx,
            )

    # Stage 5: Target not found
    preview = search_str if len(search_str) <= 300 else search_str[:300] + "... (truncated)"
    raise TargetNotFoundError(
        f"Search block (block #{block_idx}) not found in text.\n"
        f"Searched for ({n_lines} lines):\n{preview}\n"
        f"Document has {len(orig_lines)} lines. Ensure search block matches lines in target file.",
        search_preview=search_str,
        block_index=block_idx,
    )


def apply_search_replace(
    original_text: str,
    blocks: str | dict[str, Any] | list[dict[str, Any]],
) -> str:
    """
    Apply search/replace blocks or structured dictionaries against original file text.

    Accepts:
    - String with '<<<<<<< SEARCH' ... '=======' ... '>>>>>>> REPLACE' blocks.
    - Dict with {"find": "...", "replace": "..."} or {"search": "...", "replace": "..."}.
    - List of such dicts applied sequentially.
    """
    parsed_blocks: list[tuple[str, str]] = []

    if isinstance(blocks, dict):
        find_key = "find" if "find" in blocks else ("search" if "search" in blocks else None)
        if find_key is None:
            raise PatchFormatError("Dictionary patch payload must contain 'find' or 'search' key")
        parsed_blocks.append((str(blocks[find_key]), str(blocks.get("replace", ""))))
    elif isinstance(blocks, list):
        for item in blocks:
            if not isinstance(item, dict):
                raise PatchFormatError("List patch items must be dictionaries")
            find_key = "find" if "find" in item else ("search" if "search" in item else None)
            if find_key is None:
                raise PatchFormatError(
                    "Dictionary patch payload must contain 'find' or 'search' key"
                )
            parsed_blocks.append((str(item[find_key]), str(item.get("replace", ""))))
    elif isinstance(blocks, str):
        parsed_blocks = parse_search_replace_blocks(blocks)
    else:
        raise PatchFormatError(
            f"Invalid search/replace payload type: {type(blocks).__name__}. "
            "Expected str, dict, or list of dicts."
        )

    current_text = original_text
    for block_idx, (search_str, replace_str) in enumerate(parsed_blocks, start=1):
        current_text = _apply_single_search_replace(
            current_text,
            search_str,
            replace_str,
            block_idx=block_idx,
        )

    return current_text


def apply_patch(
    original_text: str,
    patch_payload: str | dict[str, Any] | list[dict[str, Any]],
) -> str:
    """
    Dispatcher to detect patch format and apply edits.

    Detects unified diffs vs search/replace blocks vs structured dictionaries.
    Attempts strict matching, falling back to fuzzy matching, and raises structured
    PatchApplicationError (AmbiguousMatchError or TargetNotFoundError) if application fails.
    """
    if isinstance(patch_payload, (dict, list)):
        return apply_search_replace(original_text, patch_payload)

    if isinstance(patch_payload, str):
        if not patch_payload.strip():
            return original_text

        # Check for search/replace block markers
        if "<<<<<<< SEARCH" in patch_payload or "<<<<<<<SEARCH" in patch_payload:
            return apply_search_replace(original_text, patch_payload)

        # Check for unified diff markers
        stripped = patch_payload.strip()
        if (
            re.search(r"^@@\s+-\d+", stripped, re.MULTILINE)
            or stripped.startswith("--- ")
            or stripped.startswith("diff --git ")
        ):
            return apply_unified_diff(original_text, patch_payload)

        raise PatchFormatError(
            "Unrecognized patch format. Expected a unified diff (with '@@' or '---') "
            "or search/replace blocks (with '<<<<<<< SEARCH')."
        )

    raise PatchFormatError(
        f"Invalid patch payload type: {type(patch_payload).__name__}. "
        "Expected str, dict, or list of dicts."
    )


def generate_unified_diff(
    original: str,
    modified: str,
    filename: str = "note.md",
) -> str:
    """
    Generate a standard unified diff string between original and modified text.

    Emits Git-compatible headers and newline handling.
    """
    orig_lines = original.splitlines(keepends=True)
    mod_lines = modified.splitlines(keepends=True)

    diff_lines = list(
        difflib.unified_diff(
            orig_lines,
            mod_lines,
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
        )
    )
    if not diff_lines:
        return ""

    result_lines: list[str] = []
    for i, line in enumerate(diff_lines):
        if line.endswith("\n"):
            result_lines.append(line)
        else:
            result_lines.append(line + "\n")
            if i >= 2:  # After file headers (--- and +++)
                result_lines.append("\\ No newline at end of file\n")

    return "".join(result_lines)
