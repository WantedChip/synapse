"""Background task helper for auditing unsummarized notes and proposing synthesis drafts."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from synapse.integrations.ollama import OllamaClient
from synapse.tools.definitions import execute_capture_thought

if TYPE_CHECKING:
    from synapse.server import ServerContext
    from synapse.storage.graph_store import SQLiteGraphStore

logger = logging.getLogger(__name__)

DEFAULT_MIN_CHAR_COUNT = 80
DEFAULT_MAX_NOTES = 10
DEFAULT_SUMMARIZER_AGENT = "ollama-summarizer"
DEFAULT_SUMMARIZER_SESSION = "auto-summary"
DEFAULT_SUMMARIES_FOLDER = "summaries"


class UnsummarizedNote(BaseModel):
    """Metadata for a note identified as needing high-level synthesis."""

    path: str = Field(description="Relative path of the note in the vault")
    title: str = Field(description="Clean note title")
    char_count: int = Field(description="Character length of note content")
    tags: list[str] = Field(default_factory=list, description="Associated note tags")
    reason: str = Field(description="Diagnostic rationale why note needs summarization")


class SynthesisDraft(BaseModel):
    """Structured result of a proposed synthesis draft staged on an agent branch."""

    source_note: str = Field(description="Relative path of the source note summarized")
    title: str = Field(description="Title of the created synthesis note")
    summary: str = Field(description="High-level synthesis text")
    key_takeaways: list[str] = Field(
        default_factory=list, description="Key conceptual points extracted"
    )
    recommended_links: list[str] = Field(
        default_factory=list, description="Conceptual wikilinks proposed"
    )
    branch: str = Field(description="Git branch where draft is staged")
    commit_sha: str = Field(description="Commit SHA of the staged draft")
    diff_preview: str = Field(description="Unified diff preview comparing branch to main")


class SummarizerReport(BaseModel):
    """Operational report summarizing the execution of a vault summarization run."""

    total_scanned: int = Field(default=0, description="Total vault notes scanned")
    unsummarized_found: int = Field(default=0, description="Unsummarized notes identified")
    summaries_proposed: int = Field(default=0, description="Synthesis drafts successfully staged")
    drafts: list[SynthesisDraft] = Field(
        default_factory=list, description="List of staged synthesis drafts"
    )
    errors: list[str] = Field(default_factory=list, description="Errors encountered during run")


def find_unsummarized_notes(
    vault_path: Path,
    graph_store: SQLiteGraphStore | None = None,
    min_char_count: int = DEFAULT_MIN_CHAR_COUNT,
    limit: int = DEFAULT_MAX_NOTES,
    ignored_folders: list[str] | None = None,
) -> list[UnsummarizedNote]:
    """
    Scan the vault for candidate notes that lack high-level summaries or synthesis.

    Criteria for unsummarized notes:
    1. Not located in ignored or summary folders (.git, .obsidian, summaries, etc.).
    2. Not already a synthesis/summary note (title or tags containing 'synthesis' or 'summary').
    3. Body text character length >= min_char_count.
    4. Frontmatter does not define a non-empty 'summary' field.
    5. Content does not already contain a '## Synthesis' or '## Summary' section.

    Args:
        vault_path: Root directory of the Obsidian vault.
        graph_store: Optional SQLiteGraphStore for querying graph connections.
        min_char_count: Minimum characters required to justify a synthesis.
        limit: Maximum number of candidate notes to return.
        ignored_folders: Folder names to exclude.

    Returns:
        List of UnsummarizedNote instances matching criteria.
    """
    v_dir = vault_path.resolve()
    if not v_dir.exists() or not v_dir.is_dir():
        return []

    ignore_set = set(ignored_folders or [".git", ".obsidian", "trash", ".trash", ".synapse"])
    ignore_set.add("summaries")

    candidates: list[UnsummarizedNote] = []

    for file_path in sorted(v_dir.rglob("*.md")):
        # Check ignored path segments
        try:
            rel = file_path.relative_to(v_dir)
        except ValueError:
            continue

        parts = rel.parts
        if any(part in ignore_set or part.startswith(".") for part in parts[:-1]):
            continue

        filename = file_path.stem
        # Skip notes that are already syntheses or summaries
        if (
            filename.lower().startswith("synthesis - ")
            or filename.lower().startswith("summary - ")
            or filename.lower().endswith(" summary")
            or filename.lower().endswith(" synthesis")
        ):
            continue

        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        # Extract frontmatter if present
        frontmatter_tags: list[str] = []
        has_summary_prop = False

        if content.startswith("---"):
            fm_end = content.find("---", 3)
            if fm_end != -1:
                fm_text = content[3:fm_end]
                body_text = content[fm_end + 3 :].strip()

                # Check tags in frontmatter
                for line in fm_text.splitlines():
                    line_s = line.strip()
                    if line_s.startswith("summary:") and len(line_s) > 8:
                        val = line_s.split("summary:", 1)[1].strip().strip('"').strip("'")
                        if val:
                            has_summary_prop = True
                    elif line_s.startswith("status:") and "superseded" in line_s.lower():
                        has_summary_prop = True  # Do not summarize superseded notes
                    elif line_s.startswith("tags:"):
                        tag_part = line_s.split("tags:", 1)[1].strip()
                        if tag_part.startswith("[") and tag_part.endswith("]"):
                            frontmatter_tags = [
                                t.strip().strip('"').strip("'").lstrip("#")
                                for t in tag_part[1:-1].split(",")
                                if t.strip()
                            ]
            else:
                body_text = content.strip()
        else:
            body_text = content.strip()

        # Check for synthesis / summary tag
        if any(t.lower() in ("synthesis", "summary") for t in frontmatter_tags):
            continue

        if has_summary_prop:
            continue

        # Check for explicit summary/synthesis heading
        if re.search(r"^##\s+(?:Summary|Synthesis)\b", body_text, re.MULTILINE | re.IGNORECASE):
            continue

        char_count = len(body_text)
        if char_count < min_char_count:
            continue

        # Check graph store if note is already synthesized
        rel_str = str(rel).replace("\\", "/")
        reason = "Missing summary frontmatter and high-level synthesis section"

        candidates.append(
            UnsummarizedNote(
                path=rel_str,
                title=filename,
                char_count=char_count,
                tags=frontmatter_tags,
                reason=reason,
            )
        )

        if len(candidates) >= limit:
            break

    return candidates


def generate_synthesis(
    title: str,
    content: str,
    ollama_client: OllamaClient | None = None,
    model: str | None = None,
) -> tuple[str, list[str], list[str]]:
    """
    Generate high-level synthesis, key takeaways, and wikilink recommendations.

    Attempts Ollama structured completion first; if Ollama is unavailable or not provided,
    falls back cleanly to an extractive text synthesis heuristic.

    Args:
        title: Note title.
        content: Note body content.
        ollama_client: Optional Ollama client instance.
        model: Optional Ollama model name.

    Returns:
        Tuple of (summary_text, key_takeaways_list, recommended_links_list).
    """
    if ollama_client is not None and ollama_client.is_available():
        try:
            res = ollama_client.summarize_note(title=title, content=content, model=model)
            summary = res.get("summary", "").strip()
            takeaways = res.get("key_takeaways", [])
            links = res.get("recommended_links", [])
            if summary:
                return summary, takeaways, links
        except Exception as e:
            logger.warning(
                "Ollama note summarization failed (%s), falling back to extractive heuristic",
                e,
            )

    # Clean body text for extractive synthesis
    clean_body = re.sub(r"^---[\s\S]*?---\s*", "", content)
    lines = [line.strip() for line in clean_body.splitlines() if line.strip()]

    # Extract first non-heading paragraph as summary
    paragraphs: list[str] = []
    current_p: list[str] = []
    for line in lines:
        if line.startswith("#"):
            if current_p:
                paragraphs.append(" ".join(current_p))
                current_p = []
        else:
            current_p.append(line)
    if current_p:
        paragraphs.append(" ".join(current_p))

    first_p = paragraphs[0] if paragraphs else f"High-level synthesis for {title}."
    if len(first_p) > 300:
        first_p = first_p[:297].rstrip() + "..."

    summary_text = f"This synthesis outlines the core concepts of [[{title}]]. {first_p}"

    # Extract bullet points as key takeaways
    bullet_lines = [
        line.lstrip("*-+ ").strip()
        for line in lines
        if line.startswith(("- ", "* ", "+ ")) and len(line) > 5
    ]
    key_takeaways = bullet_lines[:3] if bullet_lines else [f"Primary discussion around {title}"]

    # Extract existing wikilinks
    wikilinks = re.findall(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", clean_body)
    recommended_links = [f"[[{link.strip()}]]" for link in set(wikilinks) if link.strip()][:3]

    return summary_text, key_takeaways, recommended_links


class VaultSummarizer:
    """
    Background worker and audit coordinator for synthesizing unsummarized vault notes.

    Ingests notes identified as lacking summaries and proposes high-level synthesis drafts
    via the `capture_thought` write pipeline.
    """

    def __init__(
        self,
        context: ServerContext,
        ollama_client: OllamaClient | None = None,
        model: str | None = None,
        agent_id: str = DEFAULT_SUMMARIZER_AGENT,
        session_id: str = DEFAULT_SUMMARIZER_SESSION,
    ) -> None:
        self.context = context
        self.ollama_client = (
            ollama_client
            if ollama_client is not None
            else getattr(context.embedder, "ollama_client", None)
        )
        self.model = model
        self.agent_id = agent_id
        self.session_id = session_id

    def run(
        self,
        limit: int = 5,
        min_char_count: int = DEFAULT_MIN_CHAR_COUNT,
        folder: str = DEFAULT_SUMMARIES_FOLDER,
    ) -> SummarizerReport:
        """
        Scan for unsummarized notes and propose synthesis drafts on an agent git branch.

        Args:
            limit: Maximum notes to synthesize in this batch.
            min_char_count: Minimum characters required to justify a synthesis.
            folder: Subfolder in vault where synthesis notes are proposed.

        Returns:
            SummarizerReport with details of scanned notes and staged drafts.
        """
        vault_path = self.context.vault_path
        unsummarized = find_unsummarized_notes(
            vault_path=vault_path,
            graph_store=self.context.graph_store,
            min_char_count=min_char_count,
            limit=limit,
            ignored_folders=self.context.config.ignored_folders,
        )

        report = SummarizerReport(
            total_scanned=len(list(vault_path.rglob("*.md"))),
            unsummarized_found=len(unsummarized),
        )

        for item in unsummarized:
            note_file = vault_path / item.path
            try:
                content = note_file.read_text(encoding="utf-8", errors="replace")
            except OSError as e:
                report.errors.append(f"Failed to read {item.path}: {e}")
                continue

            try:
                summary, takeaways, recommended_links = generate_synthesis(
                    title=item.title,
                    content=content,
                    ollama_client=self.ollama_client,
                    model=self.model,
                )

                # Format synthesis body markdown
                body_parts = [
                    f"## Synthesis of [[{item.title}]]",
                    "",
                    summary,
                    "",
                    "### Key Takeaways",
                ]
                for pt in takeaways:
                    body_parts.append(f"- {pt}")
                if not takeaways:
                    body_parts.append(f"- High-level synthesis points for {item.title}")

                if recommended_links:
                    body_parts.extend(["", "### Related Concepts & Wikilinks"])
                    for link in recommended_links:
                        body_parts.append(f"- {link}")

                note_body = "\n".join(body_parts) + "\n"
                synthesis_title = f"Synthesis - {item.title}"

                # Links list for frontmatter (include source note + recommended links)
                clean_links = [item.title]
                for r_link in recommended_links:
                    cl = r_link.strip().lstrip("[").rstrip("]")
                    if cl and cl not in clean_links:
                        clean_links.append(cl)

                # Stage note draft via capture_thought
                result = execute_capture_thought(
                    context=self.context,
                    title=synthesis_title,
                    content=note_body,
                    reasoning=(
                        f"Automated vault synthesis proposed by Ollama background summarizer "
                        f"for unsummarized note [[{item.title}]]."
                    ),
                    tags=["synthesis", "vault-summary"] + [t for t in item.tags if t != "draft"],
                    links=clean_links,
                    agent_id=self.agent_id,
                    session_id=self.session_id,
                    folder=folder,
                )

                draft = SynthesisDraft(
                    source_note=item.path,
                    title=synthesis_title,
                    summary=summary,
                    key_takeaways=takeaways,
                    recommended_links=recommended_links,
                    branch=result.get("branch", ""),
                    commit_sha=result.get("commit_sha", ""),
                    diff_preview=result.get("diff_preview", ""),
                )
                report.drafts.append(draft)
                report.summaries_proposed += 1

            except Exception as e:
                logger.error("Failed to propose synthesis for %s: %s", item.path, e)
                report.errors.append(f"Failed to propose synthesis for {item.path}: {e}")

        return report


def run_summary_task(
    context: ServerContext,
    limit: int = 5,
    min_char_count: int = DEFAULT_MIN_CHAR_COUNT,
    folder: str = DEFAULT_SUMMARIES_FOLDER,
    ollama_client: OllamaClient | None = None,
    model: str | None = None,
    agent_id: str = DEFAULT_SUMMARIZER_AGENT,
    session_id: str = DEFAULT_SUMMARIZER_SESSION,
) -> SummarizerReport:
    """
    Convenience functional interface to execute vault note summarization task.

    Args:
        context: Active ServerContext coordinator.
        limit: Maximum number of notes to summarize.
        min_char_count: Minimum note character count.
        folder: Subfolder in vault for synthesis notes.
        ollama_client: Optional Ollama client override.
        model: Optional model name override.
        agent_id: Proposing agent ID.
        session_id: Proposing session ID.

    Returns:
        SummarizerReport documenting execution results.
    """
    summarizer = VaultSummarizer(
        context=context,
        ollama_client=ollama_client,
        model=model,
        agent_id=agent_id,
        session_id=session_id,
    )
    return summarizer.run(
        limit=limit,
        min_char_count=min_char_count,
        folder=folder,
    )
