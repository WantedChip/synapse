"""
Cold-start context summarizer and re-hydration brief generator for Synapse.

Compiles recent multi-agent ledger activity into a compact, token-efficient Markdown brief,
enabling newly spawned agent sessions to immediately re-hydrate working memory without
cold starts or ungrounded duplicate exploration.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from synapse.ledger.session_log import DEFAULT_LEDGER_PATH, LedgerEvent, LedgerManager
from synapse.write.git_manager import normalize_branch_component

if TYPE_CHECKING:
    from synapse.write.git_manager import GitWorktreeManager

logger = logging.getLogger("synapse.ledger.summarizer")

# Heuristic token estimation ratio (approx 3.8 characters per token for Markdown/code)
CHARS_PER_TOKEN = 3.8
MAX_TOKEN_BUDGET = 500


def estimate_token_count(text: str) -> int:
    """
    Estimate LLM token count for a text string.

    Uses ~3.8 characters per token heuristic for Markdown/code text.
    """
    if not text or not text.strip():
        return 0
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def normalize_note_title(path_or_title: str) -> str:
    """
    Normalize a note path, wikilink, or filename to a clean note title.

    Examples:
        'Literature/FAIN Literature Review.md' -> 'FAIN Literature Review'
        '[[FAIN Literature Review]]' -> 'FAIN Literature Review'
        '[[Literature/FAIN Literature Review|Review]]' -> 'FAIN Literature Review'
        'Author Attribution Issues' -> 'Author Attribution Issues'
    """
    s = path_or_title.strip()
    if s.startswith("[[") and s.endswith("]]"):
        s = s[2:-2].strip()
    if "|" in s:
        s = s.split("|")[0].strip()
    if s.endswith(".md") or s.endswith(".markdown"):
        s = s.rsplit(".", 1)[0]
    p = Path(s)
    return p.name.strip()


def _parse_timestamp(ts_str: str) -> datetime | None:
    """Parse ISO 8601 UTC timestamp string to datetime object."""
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except Exception:
        return None


def _extract_read_notes(event: LedgerEvent) -> list[str]:
    """
    Extract note titles or paths read or searched in this ledger event.

    Handles get_note, search_vault, and get_graph_context parameters and result summaries.
    """
    notes: list[str] = []
    params = event.parameters or {}

    # 1. Direct parameters for get_note / get_graph_context
    for key in ("note_path", "path", "target_note", "note"):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            notes.append(val.strip())

    # 2. Check parameters for note lists (e.g. search results in params)
    for key in ("notes", "results", "matched_notes"):
        val = params.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    notes.append(item.strip())
                elif isinstance(item, dict):
                    item_path = item.get("note_path") or item.get("path") or item.get("title")
                    if isinstance(item_path, str) and item_path.strip():
                        notes.append(item_path.strip())

    # 3. Check result_summary for wikilinks [[Note Name]]
    if event.result_summary:
        wikilinks = re.findall(r"\[\[([^\]\|]+)(?:\|[^\]]+)?\]\]", event.result_summary)
        for wl in wikilinks:
            if wl.strip():
                notes.append(wl.strip())

        # Check result_summary for markdown files e.g. 'Note.md'
        md_matches = re.findall(
            r"(?:^|[\s\"'`])([a-zA-Z0-9_\-\./ ]+?\.(?:md|markdown))(?:[\s\"'`]|$)",
            event.result_summary,
        )
        for md in md_matches:
            clean_md = md.strip(" `\"'")
            if clean_md:
                notes.append(clean_md)

    # 4. For search_vault: if no explicit notes found, check query parameter
    if event.tool_name == "search_vault" and not notes:
        query = params.get("query")
        if isinstance(query, str) and query.strip():
            q_clean = query.strip()
            # If query is formatted like a note or contains wikilink
            wl_m = re.findall(r"\[\[([^\]\|]+)(?:\|[^\]]+)?\]\]", q_clean)
            if wl_m:
                for wl in wl_m:
                    notes.append(wl.strip())
            else:
                notes.append(q_clean)

    return notes


def _extract_staged_change(event: LedgerEvent) -> dict[str, str] | None:
    """
    Extract staged note creation or edit from a capture_thought or propose_edit event.

    Returns dict with 'key' (for deduplication) and 'display' (formatted Markdown string),
    e.g. {'key': '2026-06-22-1432-fain-citation-fix.md', 'display': 'Created `...`'}.
    """
    params = event.parameters or {}
    tool = event.tool_name
    summary = event.result_summary or ""

    # Check if result_summary explicitly starts with Created/Edited/Modified
    for prefix, verb in (
        ("Created ", "Created"),
        ("Draft note staged: ", "Created"),
        ("Edited ", "Edited"),
        ("Modified ", "Edited"),
        ("Draft edit staged: ", "Edited"),
    ):
        if summary.startswith(prefix):
            target = summary[len(prefix) :].strip(" `\"'")
            # If target has trailing sentence or details, extract first token / filename
            m = re.match(r"^([a-zA-Z0-9_\-\./ ]+?\.(?:md|markdown))", target)
            if m:
                target = m.group(1).strip()
            elif " " in target and not target.endswith((".md", ".markdown")):
                target = target.split(" ")[0].strip()
            p = Path(target)
            disp_target = p.name
            return {
                "key": disp_target.lower(),
                "display": f"{verb} `{disp_target}`",
            }

    # Extract target note path from parameters
    note_path: str | None = None
    for key in ("note_path", "file_path", "path", "filename"):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            note_path = val.strip()
            break

    # If capture_thought has title but no note_path, check summary or construct
    if not note_path and tool == "capture_thought":
        title = params.get("title")
        if isinstance(title, str) and title.strip():
            # Check summary for .md file
            m = re.search(r"([a-zA-Z0-9_\-\./ ]+?\.(?:md|markdown))", summary)
            if m:
                note_path = m.group(1).strip()
            else:
                note_path = f"{title.strip()}.md"

    # Search summary for any .md file name if still not found
    if not note_path and summary:
        m = re.search(r"([a-zA-Z0-9_\-\./ ]+?\.(?:md|markdown))", summary)
        if m:
            note_path = m.group(1).strip()

    if not note_path:
        return None

    target_name = Path(note_path).name
    verb = "Created" if tool == "capture_thought" else "Edited"
    return {
        "key": target_name.lower(),
        "display": f"{verb} `{target_name}`",
    }


def _extract_staged_note_path(event: LedgerEvent) -> str | None:
    """Extract the staged note filename or path from a write event."""
    params = event.parameters or {}
    for key in ("note_path", "file_path", "path", "filename"):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            return Path(val.strip()).name

    summary = event.result_summary or ""
    m = re.search(r"([a-zA-Z0-9_\-\./ ]+?\.(?:md|markdown))", summary)
    if m:
        return Path(m.group(1).strip()).name

    title = params.get("title")
    if isinstance(title, str) and title.strip():
        return f"{title.strip()}.md"

    return None


class ContextSummarizer:
    """
    Cold-start context summarizer and re-hydration brief generator.

    Inspects recent append-only session ledger events and optional Git worktree state
    to compile a structured, token-bounded Markdown summary for agent sessions.
    """

    def __init__(
        self,
        ledger: LedgerManager | Path | str | None = None,
        git_manager: GitWorktreeManager | None = None,
    ) -> None:
        """
        Initialize the context summarizer.

        Args:
            ledger: LedgerManager instance, file path to ledger.jsonl, or None for default.
            git_manager: Optional GitWorktreeManager instance to query active git branches.
        """
        if isinstance(ledger, LedgerManager):
            self.ledger = ledger
        elif isinstance(ledger, (Path, str)):
            self.ledger = LedgerManager(file_path=ledger)
        else:
            self.ledger = LedgerManager(file_path=DEFAULT_LEDGER_PATH)

        self.git_manager = git_manager

    def generate_brief(
        self,
        agent_id: str | None = None,
        session_id: str | None = None,
        window_hours: int = 24,
        max_events: int = 30,
        max_read_notes: int = 20,
        max_staged_changes: int = 15,
        max_active_branches: int = 10,
        now: datetime | None = None,
    ) -> str:
        """
        Compile recent ledger activity into a concise Markdown brief.

        Args:
            agent_id: Optional agent filter.
            session_id: Optional session filter.
            window_hours: Time window in hours to consider (default 24). Pass <= 0 for unlimited.
            max_events: Maximum recent events to evaluate (default 30). Pass <= 0 for unlimited.
            max_read_notes: Maximum read notes to list before truncating with count.
            max_staged_changes: Maximum staged changes to list before truncating with count.
            max_active_branches: Maximum branches to list before truncating with count.
            now: Optional reference UTC timestamp (defaults to datetime.now(UTC)).

        Returns:
            Structured Markdown string under 500 tokens.
        """
        ref_time = now if now is not None else datetime.now(UTC)
        if ref_time.tzinfo is None:
            ref_time = ref_time.replace(tzinfo=UTC)
        else:
            ref_time = ref_time.astimezone(UTC)

        cutoff: datetime | None = None
        if window_hours is not None and window_hours > 0:
            cutoff = ref_time - timedelta(hours=window_hours)

        # 1. Fetch recent events newest-first
        events = self.ledger.get_events(
            agent_id=agent_id,
            session_id=session_id,
            limit=None,
            reverse=True,
            include_archived=True,
        )

        recent_events: list[LedgerEvent] = []
        for ev in events:
            if cutoff is not None:
                ev_dt = _parse_timestamp(ev.timestamp)
                if ev_dt is not None and ev_dt < cutoff:
                    continue
            recent_events.append(ev)
            if max_events is not None and max_events > 0 and len(recent_events) >= max_events:
                break

        # Sort to chronological order (oldest to newest) by timestamp
        def _ev_time(e: LedgerEvent) -> datetime:
            t = _parse_timestamp(e.timestamp)
            return t if t is not None else datetime.min.replace(tzinfo=UTC)

        recent_events.sort(key=_ev_time)

        # 2. Extract active unmerged branches
        active_branches: dict[str, int] = {}
        ledger_branch_notes: dict[str, set[str]] = defaultdict(set)

        # Track staged notes per branch from write events
        for ev in recent_events:
            if ev.tool_name in ("capture_thought", "propose_edit"):
                branch_name = ev.parameters.get("branch")
                if not branch_name:
                    clean_agent = normalize_branch_component(ev.agent_id)
                    clean_session = normalize_branch_component(ev.session_id)
                    branch_name = f"agent/{clean_agent}/{clean_session}"
                staged_path = _extract_staged_note_path(ev)
                if staged_path:
                    ledger_branch_notes[branch_name].add(staged_path)
                else:
                    if branch_name not in ledger_branch_notes:
                        ledger_branch_notes[branch_name] = set()

        # Query git_manager if available
        if self.git_manager is not None:
            try:
                git_branches = self.git_manager.list_session_branches(agent_id=agent_id)
                base_branch = self.git_manager.get_default_branch()
                for gb in git_branches:
                    if session_id is not None and not gb.endswith(f"/{session_id}"):
                        continue
                    try:
                        diff_text = self.git_manager.primary_repo.git.diff(
                            "--name-only", base_branch, gb
                        )
                        diff_files = [f.strip() for f in diff_text.splitlines() if f.strip()]
                        md_files = [f for f in diff_files if not f.startswith(".")]
                        count = len(md_files)
                        if count == 0 and gb in ledger_branch_notes:
                            count = len(ledger_branch_notes[gb])
                        active_branches[gb] = count
                    except Exception:
                        active_branches[gb] = len(ledger_branch_notes.get(gb, set()))
            except Exception as e:
                logger.debug("Failed to query git_manager branches: %s", e)

        # If git_manager wasn't provided or returned no branches, fall back to ledger branches
        if not active_branches and ledger_branch_notes:
            for gb, notes in ledger_branch_notes.items():
                active_branches[gb] = len(notes)

        # Format active branches
        branch_entries: list[str] = []
        for b, count in active_branches.items():
            count_str = f"{count} note staged" if count == 1 else f"{count} notes staged"
            branch_entries.append(f"`{b}` ({count_str})")

        if len(branch_entries) > max_active_branches:
            remaining = len(branch_entries) - max_active_branches
            branch_entries = branch_entries[:max_active_branches] + [f"... (+{remaining} more)"]

        active_branches_str = ", ".join(branch_entries) if branch_entries else "None"

        # 3. Extract and deduplicate read/searched notes
        read_notes_seen: set[str] = set()
        read_notes_list: list[str] = []

        for ev in recent_events:
            if ev.tool_name in ("get_note", "search_vault", "get_graph_context"):
                extracted = _extract_read_notes(ev)
                for raw_note in extracted:
                    norm = normalize_note_title(raw_note)
                    if norm and norm.lower() not in read_notes_seen:
                        read_notes_seen.add(norm.lower())
                        read_notes_list.append(norm)

        formatted_read_notes = [f"`[[{n}]]`" for n in read_notes_list]
        if len(formatted_read_notes) > max_read_notes:
            remaining = len(formatted_read_notes) - max_read_notes
            formatted_read_notes = formatted_read_notes[:max_read_notes] + [
                f"... (+{remaining} more)"
            ]

        read_notes_str = ", ".join(formatted_read_notes) if formatted_read_notes else "None"

        # 4. Extract staged changes
        staged_changes_seen: set[str] = set()
        staged_changes_list: list[str] = []

        for ev in recent_events:
            if ev.tool_name in ("capture_thought", "propose_edit"):
                change = _extract_staged_change(ev)
                if change:
                    if change["key"] not in staged_changes_seen:
                        staged_changes_seen.add(change["key"])
                        staged_changes_list.append(change["display"])

        if len(staged_changes_list) > max_staged_changes:
            remaining = len(staged_changes_list) - max_staged_changes
            staged_changes_list = staged_changes_list[:max_staged_changes] + [
                f"... (+{remaining} more)"
            ]

        staged_changes_str = ", ".join(staged_changes_list) if staged_changes_list else "None"

        # 5. Build compact Markdown brief
        if window_hours is not None and window_hours > 0:
            header = f"### Synapse Context Brief (Last {window_hours}h)"
        else:
            header = "### Synapse Context Brief"

        brief = (
            f"{header}\n"
            f"- **Active Branches:** {active_branches_str}\n"
            f"- **Recently Read Notes:** {read_notes_str}\n"
            f"- **Recent Staged Changes:** {staged_changes_str}"
        )

        # 6. Strictly enforce MAX_TOKEN_BUDGET
        while estimate_token_count(brief) > MAX_TOKEN_BUDGET:
            if len(formatted_read_notes) > 1 and len(formatted_read_notes) >= len(
                staged_changes_list
            ):
                formatted_read_notes.pop()
                read_notes_str = ", ".join(formatted_read_notes) + " ..."
            elif len(staged_changes_list) > 1:
                staged_changes_list.pop()
                staged_changes_str = ", ".join(staged_changes_list) + " ..."
            elif len(branch_entries) > 1:
                branch_entries.pop()
                active_branches_str = ", ".join(branch_entries) + " ..."
            else:
                break
            brief = (
                f"{header}\n"
                f"- **Active Branches:** {active_branches_str}\n"
                f"- **Recently Read Notes:** {read_notes_str}\n"
                f"- **Recent Staged Changes:** {staged_changes_str}"
            )

        return brief


def generate_context_brief(
    agent_id: str | None = None,
    session_id: str | None = None,
    window_hours: int = 24,
    max_events: int = 30,
    ledger: LedgerManager | Path | str | None = None,
    git_manager: GitWorktreeManager | None = None,
    max_read_notes: int = 20,
    max_staged_changes: int = 15,
    max_active_branches: int = 10,
    now: datetime | None = None,
) -> str:
    """
    Compile recent ledger activity into a concise Markdown brief.

    Args:
        agent_id: Optional agent filter.
        session_id: Optional session filter.
        window_hours: Time window in hours to consider (default 24). Pass <= 0 for unlimited.
        max_events: Maximum recent events to evaluate (default 30). Pass <= 0 for unlimited.
        ledger: LedgerManager instance, file path to ledger.jsonl, or None for default.
        git_manager: Optional GitWorktreeManager instance to query active git branches.
        max_read_notes: Maximum read notes to list before truncating with count.
        max_staged_changes: Maximum staged changes to list before truncating with count.
        max_active_branches: Maximum branches to list before truncating with count.
        now: Optional reference UTC timestamp.

    Returns:
        Structured Markdown string under 500 tokens.
    """
    summarizer = ContextSummarizer(ledger=ledger, git_manager=git_manager)
    return summarizer.generate_brief(
        agent_id=agent_id,
        session_id=session_id,
        window_hours=window_hours,
        max_events=max_events,
        max_read_notes=max_read_notes,
        max_staged_changes=max_staged_changes,
        max_active_branches=max_active_branches,
        now=now,
    )


def build_context_brief(
    ledger_manager: LedgerManager | Path | str | None = None,
    git_manager: GitWorktreeManager | None = None,
    agent_id: str | None = None,
    session_id: str | None = None,
    window_hours: int = 24,
    max_events: int = 30,
    ledger: LedgerManager | Path | str | None = None,
    token_budget: int = MAX_TOKEN_BUDGET,
    **kwargs: Any,
) -> str:
    """Convenience helper to generate context brief directly from ledger manager or path."""
    effective_ledger = ledger if ledger is not None else ledger_manager
    summarizer = ContextSummarizer(ledger=effective_ledger, git_manager=git_manager)
    return summarizer.generate_brief(
        agent_id=agent_id,
        session_id=session_id,
        window_hours=window_hours,
        max_events=max_events,
        **kwargs,
    )
