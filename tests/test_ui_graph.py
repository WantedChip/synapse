"""
Tests for Synapse Interactive Topological Knowledge Graph Visualizer (v0.5.4).

Validates:
- GET /api/graph serialization from SQLite (nodes, edges, wikilinks, tags, degree, stubs).
- Subgraph expansion with depth constraints (1-hop, 2-hop, isolated nodes).
- Bounded force-directed physics (velocityDecay: 0.4, alphaDecay: 0.05, alphaMin: 0.001, <= 800ms).
- Zero external CDN / network dependency constraint.
- High-contrast Swiss design system tokens (#38BDF8, #222630, #090A0C).
- HTML/JS asset linkage and UI interaction wiring.
"""

from __future__ import annotations

import math
import re
from collections.abc import Generator
from pathlib import Path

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
    """Fixture providing an initialized Git repository Obsidian vault with connected notes."""
    vault = tmp_path / "vault"
    vault.mkdir()

    repo = git.Repo.init(str(vault))
    with repo.config_writer() as config:
        config.set_value("user", "name", "Graph Tester")
        config.set_value("user", "email", "graph@synapse.local")

    # Note 1: Architecture (Hub note linking to Storage and Engine)
    note1 = vault / "Architecture.md"
    note1.write_text(
        "---\n"
        "id: 2026-10-01-1000-arch-note\n"
        "title: System Architecture\n"
        "status: reviewed\n"
        "confidence: high\n"
        "source_agent: claude-code\n"
        "tags:\n"
        "  - system\n"
        "  - core\n"
        "---\n"
        "# System Architecture\n\n"
        "Integrates [[Storage]] layer with [[Engine]] runtime.\n",
        encoding="utf-8",
    )

    # Note 2: Storage (1-hop from Architecture, links to Database)
    note2 = vault / "Storage.md"
    note2.write_text(
        "---\n"
        "id: 2026-10-01-1001-storage-note\n"
        "title: Storage Subsystem\n"
        "status: reviewed\n"
        "tags:\n"
        "  - storage\n"
        "---\n"
        "# Storage Subsystem\n\n"
        "Relies on [[Database]] for persistence.\n",
        encoding="utf-8",
    )

    # Note 3: Engine (1-hop from Architecture)
    note3 = vault / "Engine.md"
    note3.write_text(
        "---\n"
        "id: 2026-10-01-1002-engine-note\n"
        "title: Execution Engine\n"
        "status: draft\n"
        "---\n"
        "# Execution Engine\n\n"
        "Dispatches agent commands.\n",
        encoding="utf-8",
    )

    # Note 4: Database (2-hop from Architecture via Storage)
    note4 = vault / "Database.md"
    note4.write_text(
        "---\n"
        "id: 2026-10-01-1003-db-note\n"
        "title: Database Layer\n"
        "status: reviewed\n"
        "---\n"
        "# Database Layer\n\n"
        "SQLite and LanceDB tables.\n",
        encoding="utf-8",
    )

    # Note 5: Isolated note (zero incoming or outgoing links)
    note5 = vault / "Isolated.md"
    note5.write_text(
        "---\n"
        "id: 2026-10-01-1004-iso-note\n"
        "title: Isolated Notes\n"
        "status: draft\n"
        "tags:\n"
        "  - scratchpad\n"
        "---\n"
        "# Isolated Notes\n\n"
        "Standalone thought with no wikilinks yet.\n",
        encoding="utf-8",
    )

    repo.git.add(["Architecture.md", "Storage.md", "Engine.md", "Database.md", "Isolated.md"])
    repo.git.commit("-m", "Commit initial test knowledge graph")

    return vault


@pytest.fixture
def server_context(
    populated_vault: Path, mock_embedder: LocalEmbedder, tmp_path: Path
) -> Generator[ServerContext, None, None]:
    """Fixture providing initialized ServerContext with indexed knowledge graph."""
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)

    ctx = ServerContext(
        vault_path=populated_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    ctx.initialize(force_reindex=True, start_watcher=False)

    yield ctx

    ctx.shutdown()


@pytest.fixture
def client(server_context: ServerContext) -> TestClient:
    """Fixture providing Starlette TestClient configured with server_context."""
    app = create_ui_app(context=server_context)
    return TestClient(app)


class TestGraphAPIEndpoints:
    """Tests verifying backend GET /api/graph endpoint serialization and behavior."""

    def test_global_graph_returns_all_nodes_and_edges(self, client: TestClient) -> None:
        """GET /api/graph without parameters returns all indexed nodes and edges."""
        res = client.get("/api/graph")
        assert res.status_code == 200
        data = res.json()

        assert "nodes" in data
        assert "edges" in data
        assert len(data["nodes"]) >= 5
        assert len(data["edges"]) >= 3

        # Verify node fields
        node_ids = {n["id"] for n in data["nodes"]}
        assert "Architecture.md" in node_ids
        assert "Storage.md" in node_ids
        assert "Engine.md" in node_ids
        assert "Database.md" in node_ids
        assert "Isolated.md" in node_ids

        # Check edge structure
        first_edge = data["edges"][0]
        assert "id" in first_edge
        assert "source" in first_edge
        assert "target" in first_edge
        assert "type" in first_edge

    def test_subgraph_expansion_with_depth_constraints(self, client: TestClient) -> None:
        """GET /api/graph?note=Architecture.md&depth=2 expands 1-hop and 2-hop topology."""
        res = client.get("/api/graph?note=Architecture.md&depth=2")
        assert res.status_code == 200
        data = res.json()

        nodes = data["nodes"]
        edges = data["edges"]
        node_ids = {n["id"] for n in nodes}

        # Seed node and 1-hop targets
        assert "Architecture.md" in node_ids
        assert "Storage.md" in node_ids
        assert "Engine.md" in node_ids
        # 2-hop target from Storage.md
        assert "Database.md" in node_ids

        # Isolated.md should NOT be part of Architecture's 2-hop neighborhood
        assert "Isolated.md" not in node_ids

        # Verify edge endpoints are within returned nodes
        for e in edges:
            assert e["source"] in node_ids
            assert e["target"] in node_ids

    def test_subgraph_expansion_depth_one_boundary(self, client: TestClient) -> None:
        """GET /api/graph?note=Architecture.md&depth=1 limits traversal strictly to 1-hop."""
        res = client.get("/api/graph?note=Architecture.md&depth=1")
        assert res.status_code == 200
        data = res.json()

        node_ids = {n["id"] for n in data["nodes"]}
        assert "Architecture.md" in node_ids
        assert "Storage.md" in node_ids
        assert "Engine.md" in node_ids
        # 2-hop Database.md must NOT be included at depth=1
        assert "Database.md" not in node_ids

    def test_isolated_note_returns_single_node_empty_edges(self, client: TestClient) -> None:
        """GET /api/graph?note=Isolated.md returns single node with zero edges."""
        res = client.get("/api/graph?note=Isolated.md&depth=2")
        assert res.status_code == 200
        data = res.json()

        assert len(data["nodes"]) == 1
        assert data["nodes"][0]["id"] == "Isolated.md"
        assert len(data["edges"]) == 0

    def test_note_path_resolution_with_or_without_extension(self, client: TestClient) -> None:
        """Endpoint handles queries with or without .md suffix gracefully."""
        res_with_ext = client.get("/api/graph?note=Architecture.md")
        res_without_ext = client.get("/api/graph?note=Architecture")

        assert res_with_ext.status_code == 200
        assert res_without_ext.status_code == 200

        data_with = res_with_ext.json()
        data_without = res_without_ext.json()

        assert len(data_with["nodes"]) == len(data_without["nodes"])
        assert len(data_with["edges"]) == len(data_without["edges"])

    def test_node_metadata_includes_rich_frontmatter_and_tags(self, client: TestClient) -> None:
        """Serialized nodes contain status, frontmatter, tags, and human titles."""
        res = client.get("/api/graph?note=Architecture.md&depth=1")
        assert res.status_code == 200
        data = res.json()

        arch_node = next(n for n in data["nodes"] if n["id"] == "Architecture.md")
        assert arch_node["title"] == "System Architecture"
        assert arch_node["status"] == "reviewed"
        assert "system" in arch_node["tags"]
        assert "core" in arch_node["tags"]
        assert arch_node["frontmatter"]["source_agent"] == "claude-code"
        assert arch_node["frontmatter"]["confidence"] == "high"


class TestGraphAssetsAndMarkup:
    """Tests verifying HTML elements, graph.js implementation, and CSS design tokens."""

    def test_graph_js_exists_and_bundled(self) -> None:
        """synapse/ui/js/graph.js must exist and export GraphExplorer."""
        js_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "graph.js"
        assert js_file.is_file(), "synapse/ui/js/graph.js is missing"
        content = js_file.read_text(encoding="utf-8")

        assert "window.GraphExplorer" in content
        assert "SIMULATION_CONFIG" in content
        assert "ForceSimulation" in content
        assert "loadGraphForNote" in content
        assert "selectNode" in content
        assert "recenterOnNode" in content

    def test_zero_external_network_or_cdn_dependencies(self) -> None:
        """CRITICAL CONSTRAINT: ZERO external CDN or external scripts."""
        js_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "graph.js"
        content = js_file.read_text(encoding="utf-8")

        prohibited_patterns = [
            r"https?://",
            r"cdn\.",
            r"cdnjs",
            r"jsdelivr",
            r"unpkg",
            r"d3js\.org",
        ]
        for pattern in prohibited_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            assert len(matches) == 0, (
                f"Found prohibited external network/CDN reference matching '{pattern}' in graph.js"
            )

    def test_index_html_includes_graph_components(self) -> None:
        """index.html must load graph.js and contain required canvas viewport elements."""
        html_file = Path(__file__).parent.parent / "synapse" / "ui" / "index.html"
        content = html_file.read_text(encoding="utf-8")

        # Script tags in order: diff.js -> conflict.js -> graph.js -> app.js
        assert '<script src="/js/diff.js"></script>' in content
        assert '<script src="/js/conflict.js"></script>' in content
        assert '<script src="/js/graph.js"></script>' in content
        assert '<script src="/js/app.js"></script>' in content

        diff_pos = content.find('src="/js/diff.js"')
        graph_pos = content.find('src="/js/graph.js"')
        app_pos = content.find('src="/js/app.js"')
        assert diff_pos < graph_pos < app_pos, "Script tags must be loaded in correct order"

        # Canvas and Right Rail containers
        assert 'id="graph-panel"' in content
        assert 'id="graph-viewport"' in content
        assert 'id="graph-canvas"' in content
        assert 'id="graph-legend"' in content
        assert 'id="graph-empty-badge"' in content
        assert "Isolated note — propose wikilinks with" in content
        assert 'id="backlinks-tray"' in content
        assert 'id="backlinks-list"' in content
        assert 'id="backlinks-count"' in content
        assert 'id="meta-note-summary"' in content

    def test_css_styling_tokens(self) -> None:
        """style.css must define High-Contrast Swiss styles for graph and inspector."""
        css_file = Path(__file__).parent.parent / "synapse" / "ui" / "css" / "style.css"
        content = css_file.read_text(encoding="utf-8")

        assert ".graph-viewport" in content
        assert "#graph-canvas" in content
        assert ".graph-empty-badge" in content
        assert ".graph-overlay-hint" in content
        assert ".backlink-item" in content
        assert ".backlink-direction" in content
        assert ".backlink-title" in content
        assert ".meta-summary-row" in content
        assert ".meta-val-summary" in content


class TestForceSimulationPhysicsConstraints:
    """Tests verifying simulation config constraints, cooling math, and equilibrium bounding."""

    def test_simulation_parameter_constants(self) -> None:
        """SIMULATION_CONFIG in graph.js must strictly match specified decay parameters."""
        js_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "graph.js"
        content = js_file.read_text(encoding="utf-8")

        # velocityDecay: 0.4
        assert re.search(r"velocityDecay:\s*0\.4", content) is not None
        # alphaDecay: 0.05
        assert re.search(r"alphaDecay:\s*0\.05", content) is not None
        # alphaMin: 0.001
        assert re.search(r"alphaMin:\s*0\.001", content) is not None
        # maxDurationMs: 800 (or <= 800ms)
        assert re.search(r"maxDurationMs:\s*800", content) is not None

    def test_color_tokens_in_graph_js(self) -> None:
        """graph.js must render active note in Synaptic Blue and hairline edges in #222630."""
        js_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "graph.js"
        content = js_file.read_text(encoding="utf-8")

        # Electric Synaptic Blue (#38BDF8)
        assert "#38BDF8" in content
        # Hairline Edge (#222630)
        assert "#222630" in content
        # Deep Obsidian Basalt (#090A0C)
        assert "#090A0C" in content

    def test_simulation_cooling_math_guarantees_rest_within_800ms(self) -> None:
        """
        Mathematical proof of cooling convergence:
        Given alpha_0 = 1.0, alphaDecay = 0.05, alphaMin = 0.001.
        At each step: alpha_{t+1} = alpha_t * (1 - alphaDecay).
        With 3 substeps per frame @ 60fps (16.67ms/frame):
        Simulation must halt in <= 800ms.
        """
        alpha = 1.0
        alpha_decay = 0.05
        alpha_min = 0.001
        substeps_per_frame = 3
        frame_duration_ms = 1000.0 / 60.0  # 16.666 ms

        step_count = 0
        while alpha >= alpha_min:
            alpha *= 1.0 - alpha_decay
            step_count += 1

        # Mathematical step count: log(0.001) / log(0.95) ~= 134.6 -> 135 steps
        expected_steps = math.ceil(math.log(alpha_min) / math.log(1.0 - alpha_decay))
        assert step_count == expected_steps
        assert step_count == 135

        # Total frames required at 3 substeps per frame
        frames_required = math.ceil(step_count / substeps_per_frame)
        total_time_ms = frames_required * frame_duration_ms

        # Total time is ~750ms, strictly <= 800ms
        assert total_time_ms <= 800.0, (
            f"Simulation took {total_time_ms}ms, which exceeds 800ms limit"
        )
        assert total_time_ms >= 700.0, "Simulation cooled unrealistically fast"

    def test_interaction_handlers_implemented_in_graph_js(self) -> None:
        """graph.js must implement hover illumination, click, double click, and drag."""
        js_file = Path(__file__).parent.parent / "synapse" / "ui" / "js" / "graph.js"
        content = js_file.read_text(encoding="utf-8")

        # Hover
        assert "mousemove" in content
        assert "state.hoveredNode" in content
        # Click
        assert "selectNode" in content
        # Double Click
        assert "dblclick" in content
        assert "recenterOnNode" in content
        # Drag
        assert "mousedown" in content
        assert "state.draggedNode" in content
        # Isolated empty state badge
        assert "emptyBadge" in content
        assert "isIsolated" in content
