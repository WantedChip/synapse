"""Unit tests for dual-mode patch engine (unified diff + search/replace blocks)."""

from __future__ import annotations

import pytest

from synapse.write.patcher import (
    AmbiguousMatchError,
    PatchApplicationError,
    PatchError,
    PatchFormatError,
    TargetNotFoundError,
    apply_patch,
    apply_search_replace,
    apply_unified_diff,
    generate_unified_diff,
    parse_search_replace_blocks,
    parse_unified_diff,
)

# ============================================================================
# 1. Unified Diff Applicator Tests
# ============================================================================


class TestUnifiedDiffApplicator:
    """Tests for standard unified diff parsing and application."""

    def test_single_hunk_substitution(self) -> None:
        """Applies a single hunk substitution cleanly."""
        original = "# Note Title\n\nInitial draft content.\n\nFooter note.\n"
        diff = (
            "--- a/note.md\n"
            "+++ b/note.md\n"
            "@@ -2,3 +2,3 @@\n"
            " \n"
            "-Initial draft content.\n"
            "+Revised and updated content.\n"
            " \n"
        )
        result = apply_unified_diff(original, diff)
        expected = "# Note Title\n\nRevised and updated content.\n\nFooter note.\n"
        assert result == expected

    def test_single_hunk_insertion(self) -> None:
        """Inserts lines into an existing document."""
        original = "# Title\n\nLine 1\nLine 2\n"
        diff = (
            "--- a/note.md\n"
            "+++ b/note.md\n"
            "@@ -3,2 +3,4 @@\n"
            " Line 1\n"
            "+Line 1.5 (inserted)\n"
            "+Line 1.6 (inserted)\n"
            " Line 2\n"
        )
        result = apply_unified_diff(original, diff)
        expected = "# Title\n\nLine 1\nLine 1.5 (inserted)\nLine 1.6 (inserted)\nLine 2\n"
        assert result == expected

    def test_single_hunk_deletion(self) -> None:
        """Deletes lines from an existing document."""
        original = "Line 1\nLine 2 to delete\nLine 3 to delete\nLine 4\n"
        diff = (
            "--- a/note.md\n"
            "+++ b/note.md\n"
            "@@ -1,4 +1,2 @@\n"
            " Line 1\n"
            "-Line 2 to delete\n"
            "-Line 3 to delete\n"
            " Line 4\n"
        )
        result = apply_unified_diff(original, diff)
        expected = "Line 1\nLine 4\n"
        assert result == expected

    def test_multiple_hunks_in_single_document(self) -> None:
        """Applies multiple separated hunks sequentially."""
        original = (
            "Header\n\n"
            "Section 1\n"
            "Content 1A\n"
            "Content 1B\n\n"
            "Section 2\n"
            "Content 2A\n"
            "Content 2B\n\n"
            "Footer\n"
        )
        diff = (
            "--- a/note.md\n"
            "+++ b/note.md\n"
            "@@ -3,3 +3,3 @@\n"
            " Section 1\n"
            "-Content 1A\n"
            "+Content 1A (modified)\n"
            " Content 1B\n"
            "@@ -7,3 +7,4 @@\n"
            " Section 2\n"
            " Content 2A\n"
            "+Content 2A.5 (added)\n"
            " Content 2B\n"
        )
        result = apply_unified_diff(original, diff)
        expected = (
            "Header\n\n"
            "Section 1\n"
            "Content 1A (modified)\n"
            "Content 1B\n\n"
            "Section 2\n"
            "Content 2A\n"
            "Content 2A.5 (added)\n"
            "Content 2B\n\n"
            "Footer\n"
        )
        assert result == expected

    def test_apply_diff_to_empty_file(self) -> None:
        """Creates new content from diff against an empty file."""
        original = ""
        diff = "--- /dev/null\n+++ b/note.md\n@@ -0,0 +1,2 @@\n+First line\n+Second line\n"
        result = apply_unified_diff(original, diff)
        assert result == "First line\nSecond line\n"

    def test_apply_diff_deleting_entire_file(self) -> None:
        """Deletes all lines in a file resulting in an empty string."""
        original = "Line 1\nLine 2\n"
        diff = "--- a/note.md\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-Line 1\n-Line 2\n"
        result = apply_unified_diff(original, diff)
        assert result == ""

    def test_line_drift_handling(self) -> None:
        """Gracefully applies hunk when target lines shifted slightly due to outside edits."""
        # Target was originally at line 3, but is now at line 6
        original = "New Intro 1\nNew Intro 2\nNew Intro 3\nTarget A\nTarget B\nTarget C\n"
        diff = "@@ -1,3 +1,3 @@\n Target A\n-Target B\n+Target B (modified)\n Target C\n"
        result = apply_unified_diff(original, diff)
        assert (
            result
            == "New Intro 1\nNew Intro 2\nNew Intro 3\nTarget A\nTarget B (modified)\nTarget C\n"
        )

    def test_whitespace_variation_in_hunk_context(self) -> None:
        """Applies hunk when context lines have trailing whitespace differences."""
        original = "Context 1   \nTarget line\nContext 2\t\n"
        diff = "@@ -1,3 +1,3 @@\n Context 1\n-Target line\n+New target line\n Context 2\n"
        result = apply_unified_diff(original, diff)
        assert result == "Context 1   \nNew target line\nContext 2\t\n"

    def test_no_newline_at_eof_handling(self) -> None:
        """Handles diffs with '\\ No newline at end of file' markers accurately."""
        # Original has no newline, replacement adds newline
        original = "Line 1\nLine 2"
        diff = (
            "--- a/note.md\n"
            "+++ b/note.md\n"
            "@@ -1,2 +1,2 @@\n"
            " Line 1\n"
            "-Line 2\n"
            "\\ No newline at end of file\n"
            "+Line 2 updated\n"
        )
        result = apply_unified_diff(original, diff)
        assert result == "Line 1\nLine 2 updated\n"

        # Original has newline, replacement omits newline
        original_with_nl = "Line 1\nLine 2\n"
        diff_strip_nl = (
            "--- a/note.md\n"
            "+++ b/note.md\n"
            "@@ -1,2 +1,2 @@\n"
            " Line 1\n"
            "-Line 2\n"
            "+Line 2 updated\n"
            "\\ No newline at end of file\n"
        )
        result_stripped = apply_unified_diff(original_with_nl, diff_strip_nl)
        assert result_stripped == "Line 1\nLine 2 updated"


# ============================================================================
# 2. Search/Replace Block Applicator Tests
# ============================================================================


class TestSearchReplaceApplicator:
    """Tests for search/replace block parsing and application."""

    def test_single_search_replace_block(self) -> None:
        """Applies a single search/replace block."""
        original = "# Knowledge Base\n\nStatus: Pending review\n\nTags: #agent\n"
        patch = "<<<<<<< SEARCH\nStatus: Pending review\n=======\nStatus: Approved\n>>>>>>> REPLACE"
        result = apply_search_replace(original, patch)
        expected = "# Knowledge Base\n\nStatus: Approved\n\nTags: #agent\n"
        assert result == expected

    def test_multiple_sequential_blocks(self) -> None:
        """Applies multiple search/replace blocks sequentially in a single document."""
        original = "# Roadmap\n\n## Phase 1\nStatus: planning\n\n## Phase 2\nStatus: planning\n"
        patch = (
            "Here is the first update:\n"
            "<<<<<<< SEARCH\n"
            "## Phase 1\nStatus: planning\n"
            "=======\n"
            "## Phase 1\nStatus: in-progress\n"
            ">>>>>>> REPLACE\n\n"
            "And here is the second update:\n"
            "<<<<<<< SEARCH\n"
            "## Phase 2\nStatus: planning\n"
            "=======\n"
            "## Phase 2\nStatus: queued\n"
            ">>>>>>> REPLACE\n"
        )
        result = apply_search_replace(original, patch)
        expected = "# Roadmap\n\n## Phase 1\nStatus: in-progress\n\n## Phase 2\nStatus: queued\n"
        assert result == expected

    def test_search_replace_inside_code_fence(self) -> None:
        """Parses search/replace blocks even when wrapped in markdown code fences."""
        original = "Alpha\nBeta\nGamma\n"
        patch = "```diff\n<<<<<<< SEARCH\nBeta\n=======\nBETA\n>>>>>>> REPLACE\n```\n"
        result = apply_search_replace(original, patch)
        assert result == "Alpha\nBETA\nGamma\n"

    def test_empty_replacement_deletion(self) -> None:
        """Deletes matching text when replacement block is empty."""
        original = "Line 1\nLine to delete\nLine 3\n"
        patch = "<<<<<<< SEARCH\nLine to delete\n=======\n>>>>>>> REPLACE"
        result = apply_search_replace(original, patch)
        assert result == "Line 1\nLine 3\n"

    def test_replace_at_file_boundaries(self) -> None:
        """Replaces text at the very top and very bottom of a file."""
        original = "Top Line\nMiddle Line\nBottom Line\n"

        # Top
        patch_top = "<<<<<<< SEARCH\nTop Line\n=======\nNew Top Line\n>>>>>>> REPLACE"
        res_top = apply_search_replace(original, patch_top)
        assert res_top == "New Top Line\nMiddle Line\nBottom Line\n"

        # Bottom
        patch_bottom = "<<<<<<< SEARCH\nBottom Line\n=======\nNew Bottom Line\n>>>>>>> REPLACE"
        res_bottom = apply_search_replace(original, patch_bottom)
        assert res_bottom == "Top Line\nMiddle Line\nNew Bottom Line\n"


# ============================================================================
# 3. Fuzzy Matching & Whitespace Resilience Tests
# ============================================================================


class TestFuzzyMatching:
    """Tests for CRLF, trailing whitespace, and indentation drift resilience."""

    def test_crlf_original_with_lf_search_block(self) -> None:
        """Applies an LF-formatted search block to a CRLF document and preserves CRLF."""
        original = "Line 1\r\nLine 2\r\nLine 3\r\n"
        patch = "<<<<<<< SEARCH\nLine 2\n=======\nLine 2 modified\n>>>>>>> REPLACE"
        result = apply_search_replace(original, patch)
        assert result == "Line 1\r\nLine 2 modified\r\nLine 3\r\n"

    def test_lf_original_with_crlf_search_block(self) -> None:
        """Applies a CRLF-formatted search block to an LF document and preserves LF."""
        original = "Line 1\nLine 2\nLine 3\n"
        patch = "<<<<<<< SEARCH\r\nLine 2\r\n=======\r\nLine 2 modified\r\n>>>>>>> REPLACE"
        result = apply_search_replace(original, patch)
        assert result == "Line 1\nLine 2 modified\nLine 3\n"

    def test_trailing_whitespace_normalization(self) -> None:
        """Matches lines despite trailing spaces or tabs in the original document."""
        original = "def compute():   \n    x = 10\t\n    return x\n"
        patch = (
            "<<<<<<< SEARCH\n"
            "def compute():\n"
            "    x = 10\n"
            "=======\n"
            "def compute():\n"
            "    x = 20\n"
            ">>>>>>> REPLACE"
        )
        result = apply_search_replace(original, patch)
        assert result == "def compute():\n    x = 20\n    return x\n"

    def test_indentation_drift_normalization(self) -> None:
        """Adapts unindented search/replace block to indented document context."""
        original = "class Service:\n    def run(self):\n        start()\n        finish()\n"
        # The agent proposed unindented search and replace
        patch = (
            "<<<<<<< SEARCH\n"
            "def run(self):\n"
            "    start()\n"
            "    finish()\n"
            "=======\n"
            "def run(self):\n"
            "    start()\n"
            "    execute()\n"
            "    finish()\n"
            ">>>>>>> REPLACE"
        )
        result = apply_search_replace(original, patch)
        expected = (
            "class Service:\n"
            "    def run(self):\n"
            "        start()\n"
            "        execute()\n"
            "        finish()\n"
        )
        assert result == expected

    def test_indentation_drift_pre_indented_replacement(self) -> None:
        """Preserves replacement indentation when replacement was authored with file indent."""
        original = "    - item A\n    - item B\n"
        # Search is unindented, but replacement is already indented by 4 spaces
        patch = (
            "<<<<<<< SEARCH\n"
            "- item A\n"
            "- item B\n"
            "=======\n"
            "    - item A\n"
            "    - item B (modified)\n"
            ">>>>>>> REPLACE"
        )
        result = apply_search_replace(original, patch)
        expected = "    - item A\n    - item B (modified)\n"
        assert result == expected


# ============================================================================
# 4. Structured Dictionary Inputs Tests
# ============================================================================


class TestStructuredDictionaryInputs:
    """Tests for dict and list-of-dict search/replace inputs."""

    def test_dict_with_find_and_replace(self) -> None:
        """Applies a dictionary with 'find' and 'replace' keys."""
        original = "Hello world!"
        payload = {"find": "world", "replace": "Synapse"}
        result = apply_search_replace(original, payload)
        assert result == "Hello Synapse!"

    def test_dict_with_search_and_replace(self) -> None:
        """Applies a dictionary with 'search' and 'replace' keys."""
        original = "Status: active"
        payload = {"search": "active", "replace": "inactive"}
        result = apply_search_replace(original, payload)
        assert result == "Status: inactive"

    def test_list_of_dicts_applied_sequentially(self) -> None:
        """Applies a list of search/replace dictionaries in sequence."""
        original = "A = 1\nB = 2\nC = 3\n"
        payload = [
            {"find": "A = 1", "replace": "A = 10"},
            {"search": "B = 2", "replace": "B = 20"},
            {"find": "C = 3", "replace": "C = 30"},
        ]
        result = apply_search_replace(original, payload)
        assert result == "A = 10\nB = 20\nC = 30\n"

    def test_dict_missing_find_or_search_raises_format_error(self) -> None:
        """Raises PatchFormatError if dict lacks both 'find' and 'search'."""
        with pytest.raises(PatchFormatError) as exc_info:
            apply_search_replace("text", {"query": "foo", "replace": "bar"})
        assert "must contain 'find' or 'search'" in str(exc_info.value)

    def test_list_with_invalid_item_raises_format_error(self) -> None:
        """Raises PatchFormatError if list contains non-dict items."""
        with pytest.raises(PatchFormatError) as exc_info:
            apply_search_replace("text", ["not_a_dict"])  # type: ignore[list-item]
        assert "must be dictionaries" in str(exc_info.value)


# ============================================================================
# 5. Ambiguous Match Detection Tests
# ============================================================================


class TestAmbiguousMatchDetection:
    """Tests that ambiguous search targets raise AmbiguousMatchError with diagnostics."""

    def test_exact_match_ambiguous(self) -> None:
        """Raises AmbiguousMatchError when target text occurs multiple times identically."""
        original = "## Summary\nDetails here.\n\n## Summary\nOther details here.\n"
        patch = "<<<<<<< SEARCH\n## Summary\n=======\n## Detailed Summary\n>>>>>>> REPLACE"
        with pytest.raises(AmbiguousMatchError) as exc_info:
            apply_search_replace(original, patch)

        err = exc_info.value
        assert "matches 2 locations" in str(err)
        assert err.matches == [1, 4]
        assert err.search_preview == "## Summary"
        assert issubclass(AmbiguousMatchError, PatchApplicationError)

        assert issubclass(PatchApplicationError, PatchError)

    def test_trailing_whitespace_ambiguous(self) -> None:
        """Raises AmbiguousMatchError when matches are ambiguous after whitespace normalization."""
        original = "target line   \nfoo\ntarget line \nbar\n"
        patch = "<<<<<<< SEARCH\ntarget line\n=======\nnew line\n>>>>>>> REPLACE"
        with pytest.raises(AmbiguousMatchError) as exc_info:
            apply_search_replace(original, patch)

        err = exc_info.value
        assert len(err.matches) == 2
        assert 1 in err.matches
        assert 3 in err.matches

    def test_indentation_ambiguous(self) -> None:
        """Raises AmbiguousMatchError when matches are ambiguous after indentation normalization."""
        original = "    item\nfoo\n  item\nbar\n"
        patch = "<<<<<<< SEARCH\nitem\n=======\nupdated item\n>>>>>>> REPLACE"
        with pytest.raises(AmbiguousMatchError) as exc_info:
            apply_search_replace(original, patch)

        err = exc_info.value
        assert len(err.matches) == 2

    def test_unified_diff_equidistant_ambiguous(self) -> None:
        """Raises AmbiguousMatchError when unified diff target matches equidistant locations."""

        # Line numbers:
        # 1: foo
        # 2: repeat
        # 3: middle
        # 4: repeat
        # 5: bar
        # Target line in diff says line 3 (distance to line 2 is 1, distance to line 4 is 1)
        original = "foo\nrepeat\nmiddle\nrepeat\nbar\n"
        diff = "@@ -3,1 +3,1 @@\n-repeat\n+replacement\n"
        with pytest.raises(AmbiguousMatchError) as exc_info:
            apply_unified_diff(original, diff)

        assert "equidistant" in str(exc_info.value)


# ============================================================================
# 6. Target Not Found Error Tests
# ============================================================================


class TestTargetNotFoundError:
    """Tests that missing search targets raise TargetNotFoundError with rich diagnostics."""

    def test_search_block_target_not_found(self) -> None:
        """Raises TargetNotFoundError with preview and line count diagnostics."""
        original = "Line A\nLine B\nLine C\n"
        patch = "<<<<<<< SEARCH\nNonexistent Line\n=======\nReplacement\n>>>>>>> REPLACE"
        with pytest.raises(TargetNotFoundError) as exc_info:
            apply_search_replace(original, patch)

        err = exc_info.value
        assert "not found in text" in str(err)
        assert "Nonexistent Line" in str(err)
        assert err.search_preview == "Nonexistent Line"
        assert issubclass(TargetNotFoundError, PatchApplicationError)

    def test_empty_search_block_on_non_empty_file(self) -> None:
        """Raises TargetNotFoundError if search block is empty on a non-empty document."""
        original = "Some content\n"
        patch = "<<<<<<< SEARCH\n=======\nNew content\n>>>>>>> REPLACE"
        with pytest.raises(TargetNotFoundError) as exc_info:
            apply_search_replace(original, patch)
        assert "cannot be empty" in str(exc_info.value)

    def test_unified_diff_hunk_target_not_found(self) -> None:
        """Raises TargetNotFoundError when unified diff hunk target lines do not exist."""
        original = "Real Line 1\nReal Line 2\n"
        diff = "@@ -1,2 +1,2 @@\n-Completely Imaginary Line\n+Replacement\n"
        with pytest.raises(TargetNotFoundError) as exc_info:
            apply_unified_diff(original, diff)

        err = exc_info.value
        assert "failed to apply: target lines not found" in str(err)
        assert err.hunk_index == 1


# ============================================================================
# 7. Malformed Diff & Block Syntax Tests
# ============================================================================


class TestMalformedSyntaxHandling:
    """Tests syntax validation and structured PatchFormatError reporting."""

    def test_unclosed_search_block(self) -> None:
        """Raises PatchFormatError when search block is never closed."""
        patch = "<<<<<<< SEARCH\nLine 1\nLine 2"
        with pytest.raises(PatchFormatError) as exc_info:
            parse_search_replace_blocks(patch)
        assert "Unclosed search/replace block" in str(exc_info.value)

    def test_missing_separator_in_block(self) -> None:
        """Raises PatchFormatError when ======= separator is omitted."""
        patch = "<<<<<<< SEARCH\nLine 1\n>>>>>>> REPLACE"
        with pytest.raises(PatchFormatError) as exc_info:
            parse_search_replace_blocks(patch)
        assert ">>>>>>> REPLACE" in str(exc_info.value)

    def test_stray_replace_marker(self) -> None:
        """Raises PatchFormatError when >>>>>>> REPLACE appears without SEARCH."""
        patch = "Some text\n>>>>>>> REPLACE\n"
        with pytest.raises(PatchFormatError) as exc_info:
            parse_search_replace_blocks(patch)
        assert "without preceding '<<<<<<< SEARCH'" in str(exc_info.value)

    def test_stray_separator_marker(self) -> None:
        """Raises PatchFormatError when ======= appears without SEARCH."""
        patch = "Some text\n=======\n"
        with pytest.raises(PatchFormatError) as exc_info:
            parse_search_replace_blocks(patch)
        assert "without preceding '<<<<<<< SEARCH'" in str(exc_info.value)

    def test_nested_search_marker(self) -> None:
        """Raises PatchFormatError when <<<<<<< SEARCH is nested."""
        patch = "<<<<<<< SEARCH\n<<<<<<< SEARCH\n=======\n>>>>>>> REPLACE"
        with pytest.raises(PatchFormatError) as exc_info:
            parse_search_replace_blocks(patch)
        assert "Nested '<<<<<<< SEARCH'" in str(exc_info.value)

    def test_multiple_separators(self) -> None:
        """Raises PatchFormatError when multiple ======= appear in one block."""
        patch = "<<<<<<< SEARCH\nfoo\n=======\nbar\n=======\nbaz\n>>>>>>> REPLACE"
        with pytest.raises(PatchFormatError) as exc_info:
            parse_search_replace_blocks(patch)
        assert "Multiple '======='" in str(exc_info.value)

    def test_malformed_unified_diff_header(self) -> None:
        """Raises PatchFormatError when @@ header is invalid."""
        diff = "@@ bad header @@\n+foo\n"
        with pytest.raises(PatchFormatError) as exc_info:
            parse_unified_diff(diff)
        assert "Malformed unified diff hunk header" in str(exc_info.value)

    def test_no_hunks_in_diff(self) -> None:
        """Raises PatchFormatError when text contains no diff hunks or headers."""
        diff = "Random text that is not a diff\n"
        with pytest.raises(PatchFormatError) as exc_info:
            apply_unified_diff("Hello", diff)
        assert "No unified diff hunks found" in str(exc_info.value)

    def test_unrecognized_patch_format_in_apply_patch(self) -> None:
        """Raises PatchFormatError when apply_patch receives unrecognized format."""
        with pytest.raises(PatchFormatError) as exc_info:
            apply_patch("Hello", "Just some random instructions without patch syntax")
        assert "Unrecognized patch format" in str(exc_info.value)

    def test_invalid_payload_type_in_apply_patch(self) -> None:
        """Raises PatchFormatError when payload is neither str, dict, nor list."""
        with pytest.raises(PatchFormatError) as exc_info:
            apply_patch("Hello", 12345)  # type: ignore[arg-type]
        assert "Invalid patch payload type" in str(exc_info.value)


# ============================================================================
# 8. Diff Generation & Round-Trip Tests
# ============================================================================


class TestDiffGenerationAndRoundTrip:
    """Tests for generate_unified_diff and round-trip verification."""

    def test_generate_unified_diff_format(self) -> None:
        """Generates standard diff format with custom filename."""
        orig = "Line 1\nLine 2\n"
        mod = "Line 1\nLine 2 modified\n"
        diff = generate_unified_diff(orig, mod, filename="custom.md")
        assert "--- a/custom.md" in diff
        assert "+++ b/custom.md" in diff
        assert "@@ -1,2 +1,2 @@" in diff
        assert "-Line 2" in diff
        assert "+Line 2 modified" in diff

    def test_round_trip_single_hunk(self) -> None:
        """Verifies round-trip: apply_patch(orig, generate_unified_diff(orig, mod)) == mod."""
        orig = "# Architecture\n\nOverview of the system.\n\n## Components\n- Core\n- Storage\n"
        mod = (
            "# Architecture\n\nOverview of the system.\n\n"
            "## Components\n- Core\n- Storage\n- Retrieval\n"
        )
        diff = generate_unified_diff(orig, mod)

        result = apply_patch(orig, diff)
        assert result == mod

    def test_round_trip_multiple_hunks(self) -> None:
        """Verifies round-trip across multi-hunk document edits."""
        orig = (
            "Section 1\nLine 1A\nLine 1B\nLine 1C\n\n"
            "Section 2\nLine 2A\nLine 2B\nLine 2C\n\n"
            "Section 3\nLine 3A\nLine 3B\nLine 3C\n"
        )
        mod = (
            "Section 1\nLine 1A modified\nLine 1B\nLine 1C\n\n"
            "Section 2\nLine 2A\nLine 2B\nLine 2C\n\n"
            "Section 3\nLine 3A\nLine 3B\nLine 3C modified\n"
        )
        diff = generate_unified_diff(orig, mod)
        result = apply_patch(orig, diff)
        assert result == mod

    def test_round_trip_insertions_and_deletions(self) -> None:
        """Verifies round-trip with mixed insertions and deletions."""
        orig = "Alpha\nBeta\nGamma\nDelta\n"
        mod = "Alpha\nBeta 2.0\nEpsilon\n"
        diff = generate_unified_diff(orig, mod)
        result = apply_patch(orig, diff)
        assert result == mod

    def test_round_trip_without_trailing_newline(self) -> None:
        """Verifies round-trip when neither file has trailing newline."""
        orig = "Alpha\nBeta"
        mod = "Alpha\nBeta modified"
        diff = generate_unified_diff(orig, mod)
        result = apply_patch(orig, diff)
        assert result == mod

    def test_round_trip_adding_trailing_newline(self) -> None:
        """Verifies round-trip when modification adds a trailing newline."""
        orig = "Alpha\nBeta"
        mod = "Alpha\nBeta\n"
        diff = generate_unified_diff(orig, mod)
        result = apply_patch(orig, diff)
        assert result == mod

    def test_identical_text_round_trip(self) -> None:
        """Generates empty diff for identical text and round-trips cleanly."""
        text = "Nothing has changed.\n"
        diff = generate_unified_diff(text, text)
        assert diff == ""
        assert apply_patch(text, diff) == text


# ============================================================================
# 9. Dispatcher apply_patch Tests
# ============================================================================


class TestApplyPatchDispatcher:
    """Tests for the apply_patch auto-detection dispatcher."""

    def test_dispatches_unified_diff(self) -> None:
        """Auto-detects and applies unified diff."""
        orig = "Original line\n"
        diff = "@@ -1,1 +1,1 @@\n-Original line\n+Patched line\n"
        assert apply_patch(orig, diff) == "Patched line\n"

    def test_dispatches_search_replace_block(self) -> None:
        """Auto-detects and applies search/replace block string."""
        orig = "Original line\n"
        block = "<<<<<<< SEARCH\nOriginal line\n=======\nPatched line\n>>>>>>> REPLACE"
        assert apply_patch(orig, block) == "Patched line\n"

    def test_dispatches_dict_payload(self) -> None:
        """Auto-detects and applies dict search/replace."""
        orig = "Original line\n"
        payload = {"find": "Original", "replace": "Patched"}
        assert apply_patch(orig, payload) == "Patched line\n"

    def test_dispatches_list_payload(self) -> None:
        """Auto-detects and applies list-of-dicts search/replace."""
        orig = "Line 1\nLine 2\n"
        payload = [
            {"find": "Line 1", "replace": "One"},
            {"find": "Line 2", "replace": "Two"},
        ]
        assert apply_patch(orig, payload) == "One\nTwo\n"

    def test_empty_patch_string_returns_original(self) -> None:
        """Empty patch string returns original text unchanged."""
        orig = "Preserve this note intact.\n"
        assert apply_patch(orig, "") == orig
        assert apply_patch(orig, "   \n  ") == orig
