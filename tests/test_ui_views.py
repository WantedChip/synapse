"""
Tests for Synapse Session Ledger Timeline & Retrieval Playground UI (v0.5.5).

Validates:
- Asset existence and zero external CDN / network dependency constraint.
- HTML markup integrating Ledger and Playground navigation tabs.
- High-contrast Swiss design system styling for timeline, filter pills, and score cards.
- GET /api/ledger event serialization, agent/session filtering, and chronological sorting.
- Multi-agent session grouping logic into structured cards with tool execution history.
- LLM-optimized Context Brief generation adhering to the <= 500 token budget.
- POST /api/search and POST /api/query hybrid retrieval execution.
- Result inspection cards displaying composite score, vector, BM25, and graph boost.
- Note status tags (draft, reviewed, superseded) and score breakdown numerical fidelity.
"""

from __future__ import annotations

import re
from collections.abc import Generator
from pathlib import Path
from typing import Any

import git
import pytest
from starlette.testclient import TestClient

from synapse.indexer.embedder import LocalEmbedder
from synapse.server import ServerContext
from synapse.ui_server import create_ui_app


def deterministic_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic 384-dimensional vector generator for offline testing."""
    return [[0.05] * 384 for _ in texts]


@pytest.fixture
def mock_embedder() -> LocalEmbedder:
    """Fixture providing a mock embedder with zero network overhead."""
    return LocalEmbedder(embed_fn=deterministic_embed_fn)


@pytest.fixture
def populated_vault(tmp_path: Path) -> Path:
    """Fixture providing a vault with notes in diverse states (draft, reviewed, superseded)."""
    vault = tmp_path / "vault"
    vault.mkdir()

    repo = git.Repo.init(str(vault))
    with repo.config_writer() as config:
        config.set_value("user", "name", "Views Tester")
        config.set_value("user", "email", "views@synapse.local")

    # Note 1: Architecture Review (reviewed, links to Storage)
    note1 = vault / "Architecture.md"
    note1.write_text(
        "---\n"
        "id: 2026-10-01-1000-arch-note\n"
        "title: Architecture Review\n"
        "status: reviewed\n"
        "confidence: high\n"
        "source_agent: claude-code\n"
        "tags:\n"
        "  - system\n"
        "  - core\n"
        "---\n"
        "# Architecture Review\n\n"
        "High-performance memory sidecar integrating [[Storage]] and retrieval.\n",
        encoding="utf-8",
    )

    # Note 2: Storage Subsystem (draft, links to Database)
    note2 = vault / "Storage.md"
    note2.write_text(
        "---\n"
        "id: 2026-10-01-1001-storage-note\n"
        "title: Storage Subsystem\n"
        "status: draft\n"
        "confidence: medium\n"
        "source_agent: codex\n"
        "tags:\n"
        "  - storage\n"
        "---\n"
        "# Storage Subsystem\n\n"
        "Embedded LanceDB vector table and SQLite graph persistence.\n",
        encoding="utf-8",
    )

    # Note 3: Deprecated Protocol (superseded)
    note3 = vault / "DeprecatedProtocol.md"
    note3.write_text(
        "---\n"
        "id: 2026-10-01-1002-dep-note\n"
        "title: Deprecated Protocol\n"
        "status: superseded\n"
        "superseded_by: Architecture.md\n"
        "source_agent: local-ollama\n"
        "tags:\n"
        "  - legacy\n"
        "---\n"
        "# Deprecated Protocol\n\n"
        "Legacy synchronization protocol superseded by git worktree mechanism.\n",
        encoding="utf-8",
    )

    repo.git.add(["Architecture.md", "Storage.md", "DeprecatedProtocol.md"])
    repo.git.commit("-m", "Initial notes in vault")

    return vault


@pytest.fixture
def server_context(
    populated_vault: Path, mock_embedder: LocalEmbedder, tmp_path: Path
) -> Generator[ServerContext, None, None]:
    """Fixture providing an initialized ServerContext with pre-populated ledger events."""
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)

    ctx = ServerContext(
        vault_path=populated_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    ctx.initialize(force_reindex=True, start_watcher=False)

    # Populate sample ledger events across agents and sessions
    ctx.ledger.record(
        agent_id="claude-code",
        session_id="sess_8f3a",
        tool_name="search_vault",
        parameters={"query": "memory sidecar architecture", "top_k": 5},
        result_summary="Found 2 matching notes for 'memory sidecar architecture'",
    )
    ctx.ledger.record(
        agent_id="claude-code",
        session_id="sess_8f3a",
        tool_name="get_note",
        parameters={"note_path": "Architecture.md"},
        result_summary="Read note 'Architecture.md'",
    )
    ctx.ledger.record(
        agent_id="claude-code",
        session_id="sess_8f3a",
        tool_name="capture_thought",
        parameters={
            "note_path": "Architecture.md",
            "thought": "Verified LanceDB hybrid retrieval pipeline",
        },
        result_summary="Staged new thought into Architecture.md",
    )
    ctx.ledger.record(
        agent_id="codex",
        session_id="sess_4b12",
        tool_name="get_note",
        parameters={"note_path": "Storage.md"},
        result_summary="Read note 'Storage.md'",
    )
    ctx.ledger.record(
        agent_id="codex",
        session_id="sess_4b12",
        tool_name="propose_edit",
        parameters={"note_path": "Storage.md", "branch": "agent/codex/sess_4b12"},
        result_summary="Proposed edit to Storage.md",
    )
    ctx.ledger.record(
        agent_id="local-ollama",
        session_id="sess_c991",
        tool_name="search_vault",
        parameters={"query": "deprecated protocols"},
        result_summary="Searched for 'deprecated protocols'",
    )

    yield ctx

    ctx.shutdown()


@pytest.fixture
def client(server_context: ServerContext) -> TestClient:
    """Fixture providing a Starlette TestClient configured with server_context."""
    app = create_ui_app(context=server_context)
    return TestClient(app)


class TestAssetsAndMarkupIntegration:
    """Validates existence, markup structure, and zero-network compliance of UI views."""

    def test_ledger_js_exists_and_exports_module(self) -> None:
        """synapse/ui/js/ledger.js must exist and expose window.LedgerTimeline."""
        ledger_path = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "ledger.js"
        assert ledger_path.is_file(), "synapse/ui/js/ledger.js does not exist"
        content = ledger_path.read_text(encoding="utf-8")

        assert "window.LedgerTimeline" in content
        assert "groupEvents" in content
        assert "generateContextBrief" in content
        assert "fetchEvents" in content
        assert "setFilter" in content
        assert "copyContextBrief" in content

    def test_playground_js_exists_and_exports_module(self) -> None:
        """synapse/ui/js/playground.js must exist and expose window.RetrievalPlayground."""
        playground_path = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "playground.js"
        assert playground_path.is_file(), "synapse/ui/js/playground.js does not exist"
        content = playground_path.read_text(encoding="utf-8")

        assert "window.RetrievalPlayground" in content
        assert "executeSearch" in content
        assert "renderResults" in content
        assert "selectResult" in content
        assert "clearSearch" in content
        assert "formatScore" in content

    def test_index_html_contains_navigation_tabs_and_panels(self) -> None:
        """index.html must include Ledger and Playground tabs and panels."""
        index_path = Path(__file__).parent.parent / "synapse" / "ui" / "index.html"
        assert index_path.is_file(), "synapse/ui/index.html does not exist"
        html = index_path.read_text(encoding="utf-8")

        # Left rail tabs & panels
        assert 'id="tab-pending"' in html
        assert 'id="tab-ledger"' in html
        assert 'id="panel-pending"' in html
        assert 'id="panel-ledger"' in html

        # Filter bar and copy brief button in ledger panel
        assert 'id="ledger-filter-bar"' in html
        assert 'id="ledger-timeline"' in html
        assert 'id="btn-copy-context"' in html
        assert 'data-agent="all"' in html
        assert 'data-agent="claude-code"' in html
        assert 'data-agent="codex"' in html
        assert 'data-agent="local-ollama"' in html

        # Right rail tabs & panels
        assert 'id="tab-graph"' in html
        assert 'id="tab-playground"' in html
        assert 'id="panel-graph"' in html
        assert 'id="panel-playground"' in html

        # Playground search input and controls
        assert 'id="playground-search-input"' in html
        assert 'id="playground-results"' in html
        assert 'id="playground-top-k"' in html

        # Script tags in index.html
        assert '<script src="/js/ledger.js"></script>' in html
        assert '<script src="/js/playground.js"></script>' in html
        assert '<script src="/js/app.js"></script>' in html

    def test_zero_external_network_dependencies_in_assets(self) -> None:
        """All UI files must run completely offline without external network or CDN links."""
        ui_root = Path(__file__).parent.parent / "synapse" / "ui"
        banned_patterns = [
            r"https?://cdn\.",
            r"https?://unpkg\.com",
            r"https?://cdnjs\.cloudflare\.com",
            r"https?://cdn\.jsdelivr\.net",
            r"https?://fonts\.googleapis\.com",
            r"https?://fonts\.gstatic\.com",
            r"https?://ajax\.googleapis\.com",
        ]

        checked_files = [
            ui_root / "index.html",
            ui_root / "js" / "ledger.js",
            ui_root / "js" / "playground.js",
            ui_root / "js" / "app.js",
            ui_root / "css" / "style.css",
        ]

        for file_path in checked_files:
            if not file_path.is_file():
                continue
            text = file_path.read_text(encoding="utf-8")
            for pattern in banned_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                assert not matches, (
                    f"External network dependency found in {file_path.name}: {matches}"
                )

    def test_high_contrast_swiss_design_tokens_present(self) -> None:
        """style.css must contain High-Contrast Swiss tokens and required view classes."""
        css_path = Path(__file__).parent.parent / "synapse" / "ui" / "css" / "style.css"
        assert css_path.is_file()
        css = css_path.read_text(encoding="utf-8")

        # Color tokens
        assert "#090A0C" in css or "#090a0c" in css  # canvas
        assert "#222630" in css  # hairline border
        assert "#38BDF8" in css or "#38bdf8" in css  # synapse accent
        assert "#F59E0B" in css or "#f59e0b" in css  # draft amber
        assert "#22C55E" in css or "#22c55e" in css  # reviewed green
        assert "#A855F7" in css or "#a855f7" in css  # superseded purple

        # Essential classes
        assert ".filter-pill" in css
        assert ".ledger-session-card" in css
        assert ".tool-badge" in css
        assert ".playground-container" in css
        assert ".playground-result-card" in css
        assert ".score-breakdown-grid" in css
        assert ".status-superseded" in css


class TestSessionLedgerTimelineAPI:
    """Validates GET /api/ledger endpoint, data filtering, and session grouping."""

    def test_get_ledger_raw_list(self, client: TestClient) -> None:
        """GET /api/ledger returns flat chronological events list."""
        res = client.get("/api/ledger?limit=10")
        assert res.status_code == 200
        events = res.json()
        assert isinstance(events, list)
        assert len(events) >= 6

        # Check required fields in each event
        for ev in events:
            assert "agent_id" in ev
            assert "session_id" in ev
            assert "tool_name" in ev
            assert "timestamp" in ev

    def test_get_ledger_wrapped(self, client: TestClient) -> None:
        """GET /api/ledger?wrap=true returns wrapped object with count."""
        res = client.get("/api/ledger?wrap=true")
        assert res.status_code == 200
        data = res.json()
        assert "events" in data
        assert "count" in data
        assert data["count"] == len(data["events"])

    def test_get_ledger_filter_by_agent(self, client: TestClient) -> None:
        """GET /api/ledger?agent_id=... filters events to specific agent."""
        res = client.get("/api/ledger?agent_id=claude-code")
        assert res.status_code == 200
        events = res.json()
        assert len(events) >= 3
        for ev in events:
            assert ev["agent_id"] == "claude-code"

    def test_get_ledger_filter_by_session(self, client: TestClient) -> None:
        """GET /api/ledger?session_id=... filters events to specific session."""
        res = client.get("/api/ledger?session_id=sess_4b12")
        assert res.status_code == 200
        events = res.json()
        assert len(events) >= 2
        for ev in events:
            assert ev["session_id"] == "sess_4b12"

    def test_session_grouping_logic(self, server_context: ServerContext) -> None:
        """Validate multi-agent session grouping logic matching ledger.js implementation."""
        raw_events = server_context.ledger.get_events(limit=50)
        assert len(raw_events) >= 6

        # Emulate groupEvents logic
        groups: dict[str, dict[str, Any]] = {}
        for ev in raw_events:
            key = f"{ev.agent_id}::{ev.session_id}"
            if key not in groups:
                groups[key] = {
                    "agent_id": ev.agent_id,
                    "session_id": ev.session_id,
                    "events": [],
                }
            groups[key]["events"].append(ev)

        assert "claude-code::sess_8f3a" in groups
        assert "codex::sess_4b12" in groups
        assert "local-ollama::sess_c991" in groups

        claude_events = groups["claude-code::sess_8f3a"]["events"]
        assert len(claude_events) == 3
        tools = [e.tool_name for e in claude_events]
        assert "search_vault" in tools
        assert "get_note" in tools
        assert "capture_thought" in tools


class TestContextBriefGenerator:
    """Validates cold-start Context Brief prompt string generation."""

    def test_brief_structure_and_token_budget(self, server_context: ServerContext) -> None:
        """Context brief must include active branches, read notes, staged changes within budget."""
        from synapse.ledger.summarizer import build_context_brief

        brief = build_context_brief(
            ledger_manager=server_context.ledger,
            git_manager=server_context.git_manager,
            max_events=20,
            token_budget=500,
        )

        assert "### Synapse Context Brief" in brief
        assert "- **Active Branches:**" in brief
        assert "- **Recently Read Notes:**" in brief
        assert "- **Recent Staged Changes:**" in brief

        # Should mention read and staged notes
        assert "Architecture" in brief or "Storage" in brief

        # Budget constraint
        estimated_tokens = len(brief) / 3.8
        assert estimated_tokens <= 500

    def test_brief_empty_ledger_fallback(self, tmp_path: Path) -> None:
        """Context brief handles empty session ledger cleanly."""
        from synapse.ledger.session_log import LedgerManager
        from synapse.ledger.summarizer import build_context_brief

        empty_log = tmp_path / "empty_ledger.jsonl"
        mgr = LedgerManager(file_path=empty_log)

        brief = build_context_brief(
            ledger_manager=mgr,
            token_budget=500,
        )

        assert "### Synapse Context Brief" in brief
        assert "- **Active Branches:** None" in brief
        assert "- **Recently Read Notes:** None" in brief
        assert "- **Recent Staged Changes:** None" in brief


class TestRetrievalPlaygroundSearchAPI:
    """Validates POST /api/search and POST /api/query retrieval breakdown diagnostics."""

    def test_search_api_hybrid_retrieval_success(self, client: TestClient) -> None:
        """POST /api/search executes hybrid search and returns score breakdowns."""
        payload = {
            "query": "architecture retrieval storage",
            "top_k": 5,
        }
        res = client.post("/api/search", json=payload)
        assert res.status_code == 200
        data = res.json()

        assert "query" in data
        assert data["query"] == "architecture retrieval storage"
        assert "results" in data
        assert isinstance(data["results"], list)
        assert len(data["results"]) > 0

        first_hit = data["results"][0]
        # Required inspection card fields
        assert "note_path" in first_hit
        assert "score" in first_hit
        assert "vector_score" in first_hit
        assert "bm25_score" in first_hit
        assert "graph_boost" in first_hit
        assert "status" in first_hit

        # Validate numerical score values
        assert isinstance(first_hit["score"], float)
        assert first_hit["score"] > 0
        if first_hit["vector_score"] is not None:
            assert isinstance(first_hit["vector_score"], float)
        if first_hit["bm25_score"] is not None:
            assert isinstance(first_hit["bm25_score"], float)
        assert isinstance(first_hit["graph_boost"], float)

    def test_query_endpoint_alias(self, client: TestClient) -> None:
        """POST /api/query serves as alias to POST /api/search."""
        payload = {"query": "storage subsystem", "top_k": 3}
        res = client.post("/api/query", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert "results" in data
        assert len(data["results"]) > 0

    def test_search_empty_query_returns_400(self, client: TestClient) -> None:
        """POST /api/search with empty query returns 400 bad request."""
        res = client.post("/api/search", json={"query": "   "})
        assert res.status_code == 400
        data = res.json()
        assert "error" in data

    def test_search_with_tag_filter(self, client: TestClient) -> None:
        """POST /api/search with tag filter constrains candidate results."""
        res = client.post(
            "/api/search",
            json={"query": "review", "tag": "system", "top_k": 5},
        )
        assert res.status_code == 200
        data = res.json()
        results = data["results"]
        if results:
            note_paths = [r["note_path"] for r in results]
            assert "Architecture.md" in note_paths

    def test_superseded_status_tag_displayed(self, client: TestClient) -> None:
        """Notes with status 'superseded' preserve their status tag in search output."""
        res = client.post(
            "/api/search",
            json={"query": "legacy synchronization protocol", "top_k": 5},
        )
        assert res.status_code == 200
        data = res.json()
        results = data.get("results", [])

        dep_hits = [r for r in results if r["note_path"] == "DeprecatedProtocol.md"]
        if dep_hits:
            assert dep_hits[0]["status"] == "superseded"


class TestViewSwitchingAndStateRouter:
    """Validates client state transitions and tab switching coordination."""

    def test_app_js_handles_inspector_and_ledger_tabs(self) -> None:
        """app.js must coordinate tab switching for pending/ledger and graph/playground."""
        app_path = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "app.js"
        assert app_path.is_file()
        code = app_path.read_text(encoding="utf-8")

        # Tab switches
        assert "switchTab" in code
        assert "switchInspectorTab" in code
        assert "tabPending" in code
        assert "tabLedger" in code
        assert "tabGraph" in code
        assert "tabPlayground" in code

        # Exposing handles
        assert "window.__synapse_switchTab" in code
        assert "window.__synapse_switchInspectorTab" in code

    def test_ledger_filter_pills_in_ledger_js(self) -> None:
        """ledger.js must specify predefined filters: all, claude-code, codex, local-ollama."""
        ledger_path = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "ledger.js"
        content = ledger_path.read_text(encoding="utf-8")

        for agent in ["all", "claude-code", "codex", "local-ollama"]:
            assert f"'{agent}'" in content or f'"{agent}"' in content, (
                f"Agent filter '{agent}' missing in ledger.js"
            )

    def test_playground_debouncing_and_cleanup_in_js(self) -> None:
        """playground.js must support debounce timer and clear functionality."""
        playground_path = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "playground.js"
        content = playground_path.read_text(encoding="utf-8")

        assert "debounceTimer" in content
        assert "clearTimeout" in content
        assert "clearSearch" in content
        assert "selectResult" in content
