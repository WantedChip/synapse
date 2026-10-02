"""Unit and mock integration tests for Ollama LLM and embedding integration (v0.7.0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import git
import httpx
import pytest

from synapse.audit.summarizer import (
    SummarizerReport,
    SynthesisDraft,
    VaultSummarizer,
    find_unsummarized_notes,
    generate_synthesis,
    run_summary_task,
)
from synapse.config import SynapseConfig, extract_env_config, load_yaml_config
from synapse.indexer.embedder import (
    DEFAULT_OLLAMA_DIM,
    LocalEmbedder,
    OllamaEmbedder,
)
from synapse.integrations.ollama import (
    DEFAULT_OLLAMA_BASE_URL,
    OllamaClient,
    OllamaConnectionError,
    OllamaResponseError,
)
from synapse.models import MarkdownChunk
from synapse.server import ServerContext
from synapse.storage.vector import LanceVectorStore

# ============================================================================
# Helpers & Mock Transports
# ============================================================================


class MockTransport(httpx.BaseTransport):
    """Custom httpx transport returning preconfigured responses for Ollama endpoints."""

    def __init__(
        self,
        handler: Any | None = None,
        routes: dict[str, Any] | None = None,
    ) -> None:
        self.handler = handler
        self.routes = routes or {}
        self.requests: list[httpx.Request] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.handler is not None:
            return self.handler(request)

        url_path = request.url.path
        if url_path in self.routes:
            route_val = self.routes[url_path]
            if callable(route_val):
                return route_val(request)
            if isinstance(route_val, tuple):
                status_code, content = route_val
                if isinstance(content, dict | list):
                    return httpx.Response(
                        status_code=status_code,
                        content=json.dumps(content).encode("utf-8"),
                        headers={"content-type": "application/json"},
                        request=request,
                    )
                return httpx.Response(
                    status_code=status_code,
                    text=str(content),
                    request=request,
                )
            if isinstance(route_val, dict | list):
                return httpx.Response(
                    status_code=200,
                    content=json.dumps(route_val).encode("utf-8"),
                    headers={"content-type": "application/json"},
                    request=request,
                )

        # Default fallback
        return httpx.Response(status_code=404, text="Not Found", request=request)


# ============================================================================
# OllamaClient Tests
# ============================================================================


def test_ollama_client_is_available_true() -> None:
    """OllamaClient.is_available() returns True when server responds with 200."""
    transport = MockTransport(
        routes={
            "/api/tags": {"models": [{"name": "nomic-embed-text:latest"}]},
        }
    )
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client)

    assert ollama.is_available() is True
    assert len(transport.requests) == 1
    assert transport.requests[0].url.path == "/api/tags"


def test_ollama_client_is_available_false_on_connection_error() -> None:
    """OllamaClient.is_available() returns False on network timeout or connection refused."""

    def raise_connect_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused to 127.0.0.1:11434", request=req)

    transport = MockTransport(handler=raise_connect_error)
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client, connect_timeout=0.5)

    assert ollama.is_available() is False


def test_ollama_client_list_models() -> None:
    """OllamaClient.list_models() parses available models from /api/tags."""
    transport = MockTransport(
        routes={
            "/api/tags": {
                "models": [
                    {"name": "nomic-embed-text:latest", "size": 274000000},
                    {"name": "llama3:latest", "size": 4700000000},
                ]
            }
        }
    )
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client)

    models = ollama.list_models()
    assert models == ["nomic-embed-text:latest", "llama3:latest"]


def test_ollama_client_embed_single_text() -> None:
    """OllamaClient.embed() sends correct payload to /api/embeddings and extracts vector."""
    dummy_vec = [0.123, -0.456, 0.789] + [0.0] * 765

    def handle_embeddings(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        assert body["model"] == "nomic-embed-text"
        assert body["prompt"] == "Knowledge graphs and vector spaces"
        return httpx.Response(
            status_code=200,
            json={"embedding": dummy_vec},
            request=req,
        )

    transport = MockTransport(routes={"/api/embeddings": handle_embeddings})
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client, default_model="nomic-embed-text")

    result = ollama.embed("Knowledge graphs and vector spaces")
    assert len(result) == 768
    assert result[:3] == [0.123, -0.456, 0.789]


def test_ollama_client_embed_batch_via_api_embed() -> None:
    """OllamaClient.embed_batch() utilizes /api/embed batch endpoint when supported."""
    vec1 = [0.1] * 768
    vec2 = [0.2] * 768

    def handle_embed(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        assert body["model"] == "nomic-embed-text"
        assert body["input"] == ["chunk one", "chunk two"]
        return httpx.Response(
            status_code=200,
            json={"embeddings": [vec1, vec2]},
            request=req,
        )

    transport = MockTransport(routes={"/api/embed": handle_embed})
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client)

    results = ollama.embed_batch(["chunk one", "chunk two"])
    assert len(results) == 2
    assert len(results[0]) == 768
    assert results[0][0] == 0.1
    assert results[1][0] == 0.2


def test_ollama_client_embed_batch_fallback_to_api_embeddings() -> None:
    """OllamaClient.embed_batch() falls back to sequential /api/embeddings if /api/embed is 404."""
    vec = [0.5] * 768

    def handle_embeddings(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={"embedding": vec},
            request=req,
        )

    transport = MockTransport(
        routes={
            "/api/embed": (404, "Not Found"),
            "/api/embeddings": handle_embeddings,
        }
    )
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client)

    results = ollama.embed_batch(["text A", "text B"])
    assert len(results) == 2
    assert results[0] == vec
    assert results[1] == vec
    # 1 check for /api/embed (failed) + 2 calls to /api/embeddings
    assert len(transport.requests) == 3


def test_ollama_client_connection_error_raises_ollama_connection_error() -> None:
    """Network connection errors raise OllamaConnectionError with diagnostics."""

    def raise_err(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("Timed out connecting to Ollama daemon", request=req)

    transport = MockTransport(handler=raise_err)
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client)

    with pytest.raises(OllamaConnectionError) as exc_info:
        ollama.embed("test")
    assert "Failed to connect to Ollama" in str(exc_info.value)


def test_ollama_client_http_error_raises_ollama_response_error() -> None:
    """Non-200 HTTP responses raise OllamaResponseError."""
    transport = MockTransport(
        routes={
            "/api/embeddings": (500, "Internal Ollama Error: GPU OOM"),
        }
    )
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client)

    with pytest.raises(OllamaResponseError) as exc_info:
        ollama.embed("test")
    assert exc_info.value.status_code == 500
    assert "GPU OOM" in str(exc_info.value.response_text)


def test_ollama_client_generate_completion() -> None:
    """OllamaClient.generate() posts prompt to /api/generate and extracts response text."""

    def handle_gen(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        assert body["model"] == "llama3"
        assert body["prompt"] == "Summarize vault"
        assert body["stream"] is False
        return httpx.Response(
            status_code=200,
            json={"response": "The vault contains 42 notes on distributed systems.", "done": True},
            request=req,
        )

    transport = MockTransport(routes={"/api/generate": handle_gen})
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client)

    res = ollama.generate("Summarize vault", model="llama3")
    assert res == "The vault contains 42 notes on distributed systems."


def test_ollama_client_summarize_note_structured_output() -> None:
    """OllamaClient.summarize_note() returns structured summary with wikilinks."""
    json_response = json.dumps(
        {
            "summary": "Notes on Reciprocal Rank Fusion combining lexical and vector retrieval.",
            "key_takeaways": [
                "RRF balances dense and sparse ranking.",
                "Topological graph centrality acts as an adjacency bonus.",
            ],
            "recommended_links": ["[[Hybrid Search]]", "Graph Traversal"],
        }
    )

    transport = MockTransport(
        routes={
            "/api/generate": {"response": f"```json\n{json_response}\n```"},
        }
    )
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client)

    summary_result = ollama.summarize_note(
        title="RRF Notes",
        content="Reciprocal Rank Fusion integrates dense embeddings and BM25 scores.",
    )

    assert "Reciprocal Rank Fusion" in summary_result["summary"]
    assert len(summary_result["key_takeaways"]) == 2
    assert "[[Hybrid Search]]" in summary_result["recommended_links"]
    # Verify bare wikilink was normalized with brackets:
    assert "[[Graph Traversal]]" in summary_result["recommended_links"]


def test_ollama_client_context_manager() -> None:
    """OllamaClient works cleanly as a context manager."""
    with OllamaClient() as client:
        assert client.base_url == DEFAULT_OLLAMA_BASE_URL


# ============================================================================
# LocalEmbedder & Ollama Provider Integration Tests
# ============================================================================


def test_local_embedder_with_ollama_provider() -> None:
    """LocalEmbedder configured with embedding_provider='ollama' delegates to OllamaClient."""
    mock_vec = [0.42] * 768
    transport = MockTransport(
        routes={
            "/api/tags": {"models": [{"name": "nomic-embed-text:latest"}]},
            "/api/embed": {"embeddings": [mock_vec]},
        }
    )
    http_client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=http_client)

    embedder = LocalEmbedder(
        embedding_provider="ollama",
        model_name="nomic-embed-text",
        ollama_client=ollama,
    )

    res = embedder.embed_batch(["Test note content"])
    assert len(res) == 1
    assert len(res[0]) == 768
    assert res[0][0] == 0.42
    assert embedder.dimension == 768


def test_local_embedder_failover_when_ollama_offline() -> None:
    """LocalEmbedder gracefully falls over to sentence-transformers if Ollama is unreachable."""

    def raise_conn(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Daemon down", request=req)

    transport = MockTransport(handler=raise_conn)
    http_client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=http_client, connect_timeout=0.1)

    embedder = LocalEmbedder(
        embedding_provider="ollama",
        ollama_client=ollama,
        fallback_to_local=True,
    )

    # Inject mock embed_fn for sentence-transformers to test fallback cleanly offline
    dummy_st_vec = [0.99] * 384
    embedder._embed_fn = lambda texts: [dummy_st_vec for _ in texts]

    # embed_batch should trigger failover
    result = embedder.embed_batch(["Fallback query"])
    assert len(result) == 1
    assert result[0] == dummy_st_vec


def test_local_embedder_failover_during_inference() -> None:
    """If Ollama goes down mid-inference, LocalEmbedder recovers and uses local fallback."""
    is_first_call = True

    def toggle_failure(req: httpx.Request) -> httpx.Response:
        nonlocal is_first_call
        if req.url.path == "/api/tags":
            return httpx.Response(status_code=200, json={"models": []}, request=req)
        # Mid-inference failure on /api/embed
        raise httpx.ConnectError("Server crashed mid-request", request=req)

    transport = MockTransport(handler=toggle_failure)
    http_client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=http_client)

    dummy_st_vec = [0.88] * 384
    embedder = LocalEmbedder(
        embedding_provider="ollama",
        ollama_client=ollama,
        fallback_to_local=True,
    )
    # Inject fallback local embedding function
    embedder._embed_fn = lambda texts: [dummy_st_vec for _ in texts]

    result = embedder.embed_batch(["Mid-stream recovery text"])
    assert result[0] == dummy_st_vec


def test_ollama_embedder_subclass() -> None:
    """OllamaEmbedder sets embedding_provider='ollama' and default dimension 768."""
    mock_vec = [0.77] * 768
    transport = MockTransport(
        routes={
            "/api/tags": {"models": []},
            "/api/embed": {"embeddings": [mock_vec]},
        }
    )
    http_client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=http_client)

    embedder = OllamaEmbedder(client=ollama)
    assert embedder.embedding_provider == "ollama"
    assert embedder.dimension == DEFAULT_OLLAMA_DIM

    query_vec = embedder.embed_query("test query")
    assert len(query_vec) == 768
    assert query_vec[0] == 0.77


def test_embed_chunks_populates_embedding_vectors() -> None:
    """embed_chunks properly attaches Ollama embeddings to MarkdownChunk instances."""
    mock_vec = [0.33] * 768
    transport = MockTransport(
        routes={
            "/api/tags": {"models": []},
            "/api/embed": {"embeddings": [mock_vec]},
        }
    )
    http_client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=http_client)
    embedder = OllamaEmbedder(client=ollama)

    chunk = MarkdownChunk(
        id="test-chunk-1",
        note_path="Notes/Design.md",
        chunk_index=0,
        content="Architectural overview of Synapse multi-agent engine.",
    )

    result_chunks = embedder.embed_chunks([chunk])
    assert len(result_chunks) == 1
    assert result_chunks[0].embedding is not None
    assert len(result_chunks[0].embedding) == 768
    assert result_chunks[0].embedding[0] == 0.33


# ============================================================================
# LanceDB Vector Table Indexing with Ollama Embeddings
# ============================================================================


def test_lancedb_indexing_with_ollama_embeddings(tmp_path: Path) -> None:
    """Ollama-generated 768-dim embeddings are properly indexed and queried in LanceDB."""
    db_dir = tmp_path / "synapse_data"
    ollama_dim = 768

    vector_store = LanceVectorStore(
        database_dir=db_dir,
        dimension=ollama_dim,
    )

    vec1 = [0.1] * ollama_dim
    vec1[0] = 0.95  # distinct signal
    vec2 = [-0.1] * ollama_dim
    vec2[0] = -0.95

    chunk1 = MarkdownChunk(
        id="c1",
        note_path="Notes/Distributed.md",
        chunk_index=0,
        content="Distributed consensus protocols and Paxos consensus.",
        embedding=vec1,
        tags=["consensus", "distributed"],
        status="reviewed",
    )
    chunk2 = MarkdownChunk(
        id="c2",
        note_path="Notes/Gardening.md",
        chunk_index=1,
        content="Planting perennials and organic garden soil composting.",
        embedding=vec2,
        tags=["gardening"],
        status="reviewed",
    )

    vector_store.upsert_note_chunks("Notes/Distributed.md", [chunk1])
    vector_store.upsert_note_chunks("Notes/Gardening.md", [chunk2])

    assert vector_store.count() == 2

    # Query vector close to chunk1
    query_vec = [0.1] * ollama_dim
    query_vec[0] = 0.90
    results = vector_store.search(query_vec, limit=2)

    assert len(results) == 2
    assert results[0].id == "c1"
    assert results[0].note_path == "Notes/Distributed.md"
    assert results[0].score > results[1].score


# ============================================================================
# Unsummarized Notes Discovery & Background Summarizer Tests
# ============================================================================


def test_find_unsummarized_notes(tmp_path: Path) -> None:
    """find_unsummarized_notes identifies notes lacking high-level synthesis."""
    vault = tmp_path / "vault"
    vault.mkdir()

    # 1. Candidate note without summary
    (vault / "Algorithms.md").write_text(
        "---\ntags: [compsci, math]\n---\n# Algorithms\n\n"
        "Detailed explanation of Dijkstra and A* search algorithms with performance proofs.\n"
        "This note is long enough to meet the character threshold.",
        encoding="utf-8",
    )

    # 2. Note already having a summary frontmatter field
    (vault / "SummaryNote.md").write_text(
        "---\nsummary: 'Already summarized note.'\ntags: [compsci]\n---\n# Note\n\nContent here.",
        encoding="utf-8",
    )

    # 3. Note with explicit ## Summary section
    (vault / "HasHeading.md").write_text(
        "# Heading\n\n## Summary\nThis has a summary section.\n\nBody content.",
        encoding="utf-8",
    )

    # 4. Note in ignored directory
    ignored_dir = vault / ".obsidian"
    ignored_dir.mkdir()
    (ignored_dir / "plugin.md").write_text("Long text in obsidian folder", encoding="utf-8")

    # 5. Note that is too short
    (vault / "Short.md").write_text("Tiny note.", encoding="utf-8")

    candidates = find_unsummarized_notes(vault_path=vault, min_char_count=50)

    assert len(candidates) == 1
    assert candidates[0].title == "Algorithms"
    assert "compsci" in candidates[0].tags


def test_generate_synthesis_with_ollama() -> None:
    """generate_synthesis uses OllamaClient when available."""
    json_out = json.dumps(
        {
            "summary": "Overview of vector database architectures.",
            "key_takeaways": ["Columnar storage", "SIMD vector distance"],
            "recommended_links": ["[[LanceDB]]", "[[Vector Index]]"],
        }
    )
    transport = MockTransport(
        routes={
            "/api/tags": {"models": []},
            "/api/generate": {"response": json_out},
        }
    )
    client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    ollama = OllamaClient(client=client)

    summary, takeaways, links = generate_synthesis(
        title="Vector DBs",
        content="In-depth analysis of columnar vector indexes.",
        ollama_client=ollama,
    )

    assert "vector database architectures" in summary
    assert "Columnar storage" in takeaways
    assert "[[LanceDB]]" in links
    assert "[[Vector Index]]" in links


def test_generate_synthesis_extractive_fallback() -> None:
    """generate_synthesis falls back to extractive heuristic when Ollama is offline."""
    content = (
        "---\ntags: [ml, ai]\n---\n# Machine Learning Foundations\n\n"
        "Machine learning models learn patterns from training data.\n\n"
        "- Supervised learning uses labeled targets\n"
        "- Unsupervised learning discovers clusters\n\n"
        "See also [[Deep Learning]] and [[Statistics]]."
    )

    summary, takeaways, links = generate_synthesis(
        title="ML Foundations",
        content=content,
        ollama_client=None,
    )

    assert "Machine learning models" in summary
    assert any("Supervised learning" in pt for pt in takeaways)
    assert "[[Deep Learning]]" in links or "[[Statistics]]" in links


def test_vault_summarizer_proposes_thought(tmp_path: Path) -> None:
    """VaultSummarizer ingests note and stages draft on git branch via capture_thought."""
    vault = tmp_path / "vault"
    vault.mkdir()

    # Initialize a real git repo for the test vault
    repo = git.Repo.init(str(vault))
    (vault / "README.md").write_text("# Test Vault", encoding="utf-8")
    repo.index.add(["README.md"])
    repo.index.commit("Initial vault commit")

    # Add an unsummarized note
    (vault / "Architecture.md").write_text(
        "---\ntags: [system, design]\n---\n# System Architecture\n\n"
        "Synapse operates as an isolated sidecar alongside Obsidian vaults.\n"
        "- Git worktrees provide zero-touch isolation\n"
        "- LanceDB stores embedded vector representations\n\n"
        "Refer to [[Git Worktrees]] and [[Vector Search]].",
        encoding="utf-8",
    )
    repo.index.add(["Architecture.md"])
    repo.index.commit("Add Architecture note")

    # Setup ServerContext
    db_dir = tmp_path / "synapse_data"
    dummy_vec = [0.1] * 384
    embedder = LocalEmbedder(embed_fn=lambda texts: [dummy_vec for _ in texts])
    context = ServerContext(
        vault_path=vault,
        database_dir=db_dir,
        embedder=embedder,
    )

    # Mock OllamaClient for structured synthesis
    json_out = json.dumps(
        {
            "summary": "Synapse architecture leverages isolated Git worktrees and vector storage.",
            "key_takeaways": [
                "Agent branches isolate unreviewed edits.",
                "Fast-forward review merges changes cleanly.",
            ],
            "recommended_links": ["[[Git Isolation]]", "[[LanceDB Integration]]"],
        }
    )
    transport = MockTransport(
        routes={
            "/api/tags": {"models": []},
            "/api/generate": {"response": json_out},
        }
    )
    http_client = httpx.Client(transport=transport, base_url="http://localhost:11434")
    mock_ollama = OllamaClient(client=http_client)

    summarizer = VaultSummarizer(
        context=context,
        ollama_client=mock_ollama,
    )

    report: SummarizerReport = summarizer.run(limit=5, min_char_count=50)

    assert report.unsummarized_found == 1
    assert report.summaries_proposed == 1
    assert len(report.drafts) == 1

    draft: SynthesisDraft = report.drafts[0]
    assert draft.title == "Synthesis - Architecture"
    assert "Synapse architecture" in draft.summary
    assert draft.branch.startswith("agent/ollama-summarizer/")
    assert draft.commit_sha != ""
    assert "Synthesis of [[Architecture]]" in draft.diff_preview

    context.shutdown()


def test_run_summary_task_function(tmp_path: Path) -> None:
    """run_summary_task functional entrypoint executes correctly."""
    vault = tmp_path / "vault"
    vault.mkdir()
    repo = git.Repo.init(str(vault))
    (vault / "README.md").write_text("# Vault", encoding="utf-8")
    repo.index.add(["README.md"])
    repo.index.commit("Initial commit")

    (vault / "Quantum.md").write_text(
        "# Quantum Computing\n\nQubits leverage superposition and entanglement principles.\n"
        "This note covers gates, circuits, and quantum error mitigation.",
        encoding="utf-8",
    )
    repo.index.add(["Quantum.md"])
    repo.index.commit("Add Quantum note")

    context = ServerContext(
        vault_path=vault,
        database_dir=tmp_path / "db",
        embedder=LocalEmbedder(embed_fn=lambda texts: [[0.1] * 384 for _ in texts]),
    )

    report = run_summary_task(
        context=context,
        limit=2,
        min_char_count=40,
    )

    assert report.summaries_proposed == 1
    assert report.drafts[0].title == "Synthesis - Quantum"
    context.shutdown()


# ============================================================================
# Configuration Loading Tests
# ============================================================================


def test_config_ollama_provider_defaults_and_overrides() -> None:
    """SynapseConfig loads embedding_provider and ollama_base_url with defaults and overrides."""
    # Default values
    cfg = SynapseConfig(vault_path=Path.cwd())
    assert cfg.embedding_provider == "sentence-transformers"
    assert cfg.ollama_base_url == "http://localhost:11434"

    # Explicit overrides
    cfg_ollama = SynapseConfig(
        vault_path=Path.cwd(),
        embedding_provider="ollama",
        ollama_base_url="http://192.168.1.100:11434",
    )
    assert cfg_ollama.embedding_provider == "ollama"
    assert cfg_ollama.ollama_base_url == "http://192.168.1.100:11434"


def test_config_extract_env_vars() -> None:
    """extract_env_config correctly parses embedding provider and ollama URL."""
    env_dict = {
        "SYNAPSE_EMBEDDING_PROVIDER": "ollama",
        "SYNAPSE_OLLAMA_BASE_URL": "http://ollama-host:11434",
    }
    extracted = extract_env_config(env_dict)
    assert extracted["embedding_provider"] == "ollama"
    assert extracted["ollama_base_url"] == "http://ollama-host:11434"


def test_config_load_yaml_with_ollama(tmp_path: Path) -> None:
    """load_yaml_config correctly parses yaml configuration with ollama provider."""
    yaml_file = tmp_path / "synapse.yaml"
    yaml_file.write_text(
        """
vault_path: "."
embedding_provider: "ollama"
ollama_base_url: "http://localhost:11434"
model_name: "nomic-embed-text"
""",
        encoding="utf-8",
    )

    data = load_yaml_config(yaml_file)
    assert data["embedding_provider"] == "ollama"
    assert data["ollama_base_url"] == "http://localhost:11434"
    assert data["model_name"] == "nomic-embed-text"
