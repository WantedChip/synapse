"""
Multi-Agent Concurrent Write Stress Test & Conflict Verification.

Simulates parallel agent sessions writing to shared vault notes, validating:
1. Worktree branch isolation for concurrent disjoint writes and sequential fast-forward merges.
2. Conflict surfacing (HTTP 409 + 3-way hunks) for overlapping concurrent edits.
3. Thread safety and transaction integrity for SQLiteGraphStore and LanceVectorStore
   under high concurrency.
"""

from __future__ import annotations

import concurrent.futures
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any

import git
import pytest
from starlette.testclient import TestClient

from synapse.indexer.embedder import LocalEmbedder
from synapse.server import ServerContext
from synapse.storage.graph_store import SQLiteGraphStore
from synapse.storage.vector import ChunkRecord, LanceVectorStore
from synapse.tools import execute_capture_thought, execute_propose_edit
from synapse.ui_server import create_ui_app


def deterministic_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic 384-dimensional vector generator for fast, offline testing."""
    return [[0.05] * 384 for _ in texts]


@pytest.fixture
def mock_embedder() -> LocalEmbedder:
    """Fixture providing a mock embedder with zero network overhead."""
    return LocalEmbedder(embed_fn=deterministic_embed_fn)


@pytest.fixture
def git_vault(tmp_path: Path) -> Path:
    """Fixture providing an initialized Git repository Obsidian vault with initial notes."""
    vault = tmp_path / "vault"
    vault.mkdir()

    repo = git.Repo.init(str(vault))
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test Committer")
        config.set_value("user", "email", "test@synapse.local")

    # Baseline note for edit tests
    core_note = vault / "core-note.md"
    core_note.write_text(
        "---\n"
        "id: core-note\n"
        "title: Core Architecture\n"
        "tags:\n"
        "  - system\n"
        "  - architecture\n"
        "status: reviewed\n"
        "---\n"
        "# Core Architecture\n\n"
        "Synapse is an autonomous personal intelligence engine.\n\n"
        "This is the baseline paragraph to be concurrently modified by competing agents.\n\n"
        "Topological graphs and vector embeddings power its retrieval capabilities.\n",
        encoding="utf-8",
    )

    (vault / "README.md").write_text("# Multi-Agent Test Vault\n", encoding="utf-8")

    repo.git.add("core-note.md", "README.md")
    repo.git.commit("-m", "Initial baseline commit with core-note.md")

    try:
        if repo.active_branch.name != "main":
            repo.git.branch("-M", "main")
    except Exception:
        pass

    repo.close()
    return vault


@pytest.fixture
def server_context(
    git_vault: Path, mock_embedder: LocalEmbedder, tmp_path: Path
) -> Generator[ServerContext, None, None]:
    """Fixture providing an initialized ServerContext for concurrency testing."""
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)

    ctx = ServerContext(
        vault_path=git_vault,
        database_dir=db_dir,
        embedder=mock_embedder,
    )
    ctx.initialize(force_reindex=True, start_watcher=False)

    yield ctx

    ctx.shutdown()


@pytest.fixture
def client(server_context: ServerContext) -> TestClient:
    """Fixture providing a Starlette TestClient configured with server_context."""
    app = create_ui_app(context=server_context)
    return TestClient(app)


class TestMultiAgentConcurrency:
    """Multi-agent concurrent stress testing and conflict verification."""

    def test_scenario_1_disjoint_concurrent_writes(
        self, server_context: ServerContext, client: TestClient
    ) -> None:
        """
        Scenario 1: Disjoint Concurrent Writes
        - Worker A: agent_id='claude-code', session_id='sess_alpha'
        - Worker B: agent_id='ollama-local', session_id='sess_beta'
        - Worker C: agent_id='codex', session_id='sess_gamma'
        - Workers simultaneously call capture_thought creating distinct notes.
        - Verify each writes to its own isolated branch in .synapse/worktree.
        - Sequentially fast-forward merge each branch to main.
        - Verify clean commits and accurate session ledger entries.
        """
        workers = [
            {
                "agent_id": "claude-code",
                "session_id": "sess_alpha",
                "title": "Claude Concurrency Insights",
                "content": "Analysis of actor concurrency patterns by Claude Code.",
                "reasoning": "Worker A autonomous capture.",
            },
            {
                "agent_id": "ollama-local",
                "session_id": "sess_beta",
                "title": "Ollama Vector Benchmarks",
                "content": "Analysis of local embedding throughput by Ollama.",
                "reasoning": "Worker B autonomous capture.",
            },
            {
                "agent_id": "codex",
                "session_id": "sess_gamma",
                "title": "Codex Graph Topology",
                "content": "Analysis of SQLite topological DAG traversal by Codex.",
                "reasoning": "Worker C autonomous capture.",
            },
        ]

        barrier = threading.Barrier(len(workers))
        results: dict[str, dict[str, Any]] = {}
        errors: list[Exception] = []

        def worker_task(worker_info: dict[str, str]) -> None:
            try:
                # Synchronize threads so all invoke capture_thought simultaneously
                barrier.wait(timeout=10.0)
                res = execute_capture_thought(
                    context=server_context,
                    title=worker_info["title"],
                    content=worker_info["content"],
                    reasoning=worker_info["reasoning"],
                    agent_id=worker_info["agent_id"],
                    session_id=worker_info["session_id"],
                )
                results[worker_info["agent_id"]] = res
            except Exception as exc:
                errors.append(exc)

        # Launch concurrent execution
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(worker_task, w) for w in workers]
            concurrent.futures.wait(futures)

        assert not errors, f"Concurrent workers encountered errors: {errors}"
        assert len(results) == 3

        git_mgr = server_context.get_git_manager()
        primary_repo = git_mgr.primary_repo
        existing_branches = [h.name for h in primary_repo.heads]

        # 1. Verify branch isolation
        for w in workers:
            agent_id = w["agent_id"]
            sess_id = w["session_id"]
            expected_branch = f"agent/{agent_id}/{sess_id}"

            assert agent_id in results
            res = results[agent_id]
            assert res["status"] == "staged"
            assert res["branch"] == expected_branch
            assert expected_branch in existing_branches

            # Note file was written in worktree and committed to expected branch
            branch_commit = primary_repo.heads[expected_branch].commit
            file_names = [
                item.path for item in branch_commit.tree.traverse() if item.type == "blob"
            ]
            assert res["note_path"] in file_names

        # Verify that note paths are mutually distinct
        note_paths = [r["note_path"] for r in results.values()]
        assert len(set(note_paths)) == 3

        # 2. Sequentially merge each branch to main via POST /api/merge
        for w in workers:
            branch_name = f"agent/{w['agent_id']}/{w['session_id']}"
            resp = client.post("/api/merge", json={"branch": branch_name, "rebase": True})
            assert resp.status_code == 200, f"Failed to merge {branch_name}: {resp.text}"
            data = resp.json()
            assert data["status"] == "merged"
            assert data["branch"] == branch_name
            assert len(data["commit"]) == 40

        # 3. Verify clean commits on main with all notes present
        base_branch = git_mgr.get_default_branch()
        primary_repo.git.checkout(base_branch)

        for w in workers:
            res = results[w["agent_id"]]
            disk_path = server_context.vault_path / res["note_path"]
            assert disk_path.is_file(), f"Note {res['note_path']} missing from main vault!"
            content = disk_path.read_text(encoding="utf-8")
            assert w["content"] in content

        # 4. Verify session ledger entries
        ledger_entries = server_context.ledger.get_events()
        agent_ids_in_ledger = {entry.agent_id for entry in ledger_entries}
        for w in workers:
            assert w["agent_id"] in agent_ids_in_ledger

        capture_events = [e for e in ledger_entries if e.tool_name == "capture_thought"]
        assert len(capture_events) >= 3

        merge_events = [e for e in ledger_entries if e.tool_name == "merge_branch"]
        assert len(merge_events) >= 3

    def test_scenario_2_conflicting_overlapping_edits(
        self, server_context: ServerContext, client: TestClient
    ) -> None:
        """
        Scenario 2: Conflicting Overlapping Edits
        - Worker A (claude-code) and Worker B (ollama-local) simultaneously propose edits to the
          same paragraph in core-note.md.
        - Verify both modifications land safely on their respective branches.
        - Merge Worker A to main (succeeds via fast-forward).
        - Attempt merge of Worker B: verify POST /api/merge rejects with HTTP 409 conflict
          and returns 3-way conflict diff hunks without corrupting the working tree.
        """
        target_note = "core-note.md"

        worker_a = {
            "agent_id": "claude-code",
            "session_id": "sess_alpha",
            "diff_or_patch": (
                "<<<<<<< SEARCH\n"
                "This is the baseline paragraph to be concurrently modified by competing agents.\n"
                "=======\n"
                "Claude-Code proposed edit: Scalable distributed actor systems.\n"
                ">>>>>>> REPLACE\n"
            ),
            "reasoning": "Worker A rewrite of architecture section.",
        }

        worker_b = {
            "agent_id": "ollama-local",
            "session_id": "sess_beta",
            "diff_or_patch": (
                "<<<<<<< SEARCH\n"
                "This is the baseline paragraph to be concurrently modified by competing agents.\n"
                "=======\n"
                "Ollama-Local proposed edit: Lightweight embedded model inference.\n"
                ">>>>>>> REPLACE\n"
            ),
            "reasoning": "Worker B rewrite of architecture section.",
        }

        barrier = threading.Barrier(2)
        results: dict[str, dict[str, Any]] = {}
        errors: list[Exception] = []

        def edit_task(w: dict[str, str]) -> None:
            try:
                barrier.wait(timeout=10.0)
                res = execute_propose_edit(
                    context=server_context,
                    note_path=target_note,
                    diff_or_patch=w["diff_or_patch"],
                    reasoning=w["reasoning"],
                    agent_id=w["agent_id"],
                    session_id=w["session_id"],
                )
                results[w["agent_id"]] = res
            except Exception as exc:
                errors.append(exc)

        # Simultaneously propose edits
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(edit_task, w) for w in [worker_a, worker_b]]
            concurrent.futures.wait(futures)

        assert not errors, f"Concurrent workers encountered errors: {errors}"
        assert len(results) == 2

        branch_a = f"agent/{worker_a['agent_id']}/{worker_a['session_id']}"
        branch_b = f"agent/{worker_b['agent_id']}/{worker_b['session_id']}"

        assert results["claude-code"]["branch"] == branch_a
        assert results["ollama-local"]["branch"] == branch_b

        git_mgr = server_context.get_git_manager()
        primary_repo = git_mgr.primary_repo
        heads = [h.name for h in primary_repo.heads]
        assert branch_a in heads
        assert branch_b in heads

        # 1. Merge Worker A to main (succeeds)
        resp_a = client.post("/api/merge", json={"branch": branch_a, "rebase": True})
        assert resp_a.status_code == 200, f"Worker A merge failed: {resp_a.text}"
        data_a = resp_a.json()
        assert data_a["status"] == "merged"

        # Verify Worker A content is on main
        base_branch = git_mgr.get_default_branch()
        primary_repo.git.checkout(base_branch)
        note_on_main = (server_context.vault_path / target_note).read_text(encoding="utf-8")
        assert "Claude-Code proposed edit: Scalable distributed actor systems." in note_on_main

        # 2. Attempt merge of Worker B: must reject with HTTP 409 conflict
        resp_b = client.post("/api/merge", json={"branch": branch_b, "rebase": True})
        assert resp_b.status_code == 409, (
            f"Expected 409 conflict, got: {resp_b.status_code} - {resp_b.text}"
        )
        conflict_payload = resp_b.json()

        assert conflict_payload["status"] == "conflict"
        assert conflict_payload["branch"] == branch_b
        assert conflict_payload["base_branch"] == base_branch
        assert "conflicts" in conflict_payload
        assert len(conflict_payload["conflicts"]) > 0

        # Verify structured 3-way conflict diff hunks
        core_conflict = next(
            (c for c in conflict_payload["conflicts"] if c["file"] == target_note), None
        )
        assert core_conflict is not None, "Conflict for core-note.md not found in response payload"
        assert "<<<<<<<" in core_conflict["conflict_content"]
        assert "=======" in core_conflict["conflict_content"]
        assert ">>>>>>>" in core_conflict["conflict_content"]
        assert len(core_conflict["hunks"]) > 0

        # Verify working tree is NOT corrupted
        assert not primary_repo.head.is_detached
        assert primary_repo.active_branch.name == base_branch
        assert not primary_repo.is_dirty(untracked_files=False)

        # Verify file on main still contains Worker A's clean content without raw conflict markers
        current_disk_content = (server_context.vault_path / target_note).read_text(encoding="utf-8")
        assert "Claude-Code proposed edit" in current_disk_content
        assert "<<<<<<<" not in current_disk_content
        assert ">>>>>>>" not in current_disk_content

    def test_multi_agent_mixed_workload_stress(
        self, server_context: ServerContext, client: TestClient
    ) -> None:
        """
        Verify multi-agent mixed workload under concurrent stress:
        - Worker 1: captures new thought
        - Worker 2: captures new thought
        - Worker 3: proposes edit on core-note.md
        - Worker 4: executes vector similarity searches
        - Worker 5: reads graph topology and backlinks
        All 5 workers execute simultaneously without deadlocks, corruption, or failures.
        """
        barrier = threading.Barrier(5)
        errors: list[Exception] = []

        def task_capture_1() -> None:
            try:
                barrier.wait(timeout=10.0)
                execute_capture_thought(
                    context=server_context,
                    title="Mixed Worker 1 Note",
                    content="Content from mixed worker 1.",
                    reasoning="Stress testing mixed concurrent operations.",
                    agent_id="mixed-worker-1",
                    session_id="sess_m1",
                )
            except Exception as e:
                errors.append(e)

        def task_capture_2() -> None:
            try:
                barrier.wait(timeout=10.0)
                execute_capture_thought(
                    context=server_context,
                    title="Mixed Worker 2 Note",
                    content="Content from mixed worker 2.",
                    reasoning="Stress testing mixed concurrent operations.",
                    agent_id="mixed-worker-2",
                    session_id="sess_m2",
                )
            except Exception as e:
                errors.append(e)

        def task_propose_edit() -> None:
            try:
                barrier.wait(timeout=10.0)
                patch = (
                    "<<<<<<< SEARCH\n"
                    "Synapse is an autonomous personal intelligence engine.\n"
                    "=======\n"
                    "Synapse is an autonomous multi-agent intelligence engine.\n"
                    ">>>>>>> REPLACE\n"
                )
                execute_propose_edit(
                    context=server_context,
                    note_path="core-note.md",
                    diff_or_patch=patch,
                    reasoning="Mixed workload edit proposal.",
                    agent_id="mixed-worker-3",
                    session_id="sess_m3",
                )
            except Exception as e:
                errors.append(e)

        def task_vector_search() -> None:
            try:
                barrier.wait(timeout=10.0)
                for _ in range(5):
                    hits = server_context.vector_store.search([0.05] * 384, limit=3)
                    assert isinstance(hits, list)
            except Exception as e:
                errors.append(e)

        def task_graph_queries() -> None:
            try:
                barrier.wait(timeout=10.0)
                for _ in range(5):
                    nodes = server_context.graph_store.list_nodes()
                    assert isinstance(nodes, list)
                    links = server_context.graph_store.get_outgoing_links("core-note.md")
                    assert isinstance(links, list)
            except Exception as e:
                errors.append(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [
                executor.submit(task_capture_1),
                executor.submit(task_capture_2),
                executor.submit(task_propose_edit),
                executor.submit(task_vector_search),
                executor.submit(task_graph_queries),
            ]
            concurrent.futures.wait(futures)

        assert not errors, f"Mixed workload concurrency errors: {errors}"

        # Cleanly merge staged branches
        for b in [
            "agent/mixed-worker-1/sess_m1",
            "agent/mixed-worker-2/sess_m2",
            "agent/mixed-worker-3/sess_m3",
        ]:
            resp = client.post("/api/merge", json={"branch": b, "rebase": True})
            assert resp.status_code in (200, 409)


class TestConcurrentDatabaseIntegrity:
    """Verify thread-safety and transaction integrity for SQLite and LanceDB."""

    def test_concurrent_sqlite_graph_store(self, tmp_path: Path) -> None:
        """
        Verify SQLiteGraphStore handles concurrent multi-threaded operations
        (node upsert, edge upsert, backlink queries) without database lock errors or corruption.
        """
        db_path = tmp_path / "concurrent_graph.db"
        store = SQLiteGraphStore(db_path=db_path)

        thread_count = 10
        ops_per_thread = 15
        errors: list[Exception] = []

        def db_worker(worker_idx: int) -> None:
            try:
                for op_idx in range(ops_per_thread):
                    node_id = f"note-{worker_idx}-{op_idx}.md"
                    target_id = f"note-{(worker_idx + 1) % thread_count}-{op_idx}.md"

                    # Atomically sync node, links, and tags
                    store.sync_note_graph(
                        note_path=node_id,
                        title=f"Note {worker_idx}-{op_idx}",
                        mtime=1000.0 + op_idx,
                        status="draft",
                        links=[target_id],
                        tags=[f"worker-{worker_idx}", "test"],
                    )

                    # Read operations
                    fetched_node = store.get_node(node_id)
                    assert fetched_node is not None
                    assert fetched_node.title == f"Note {worker_idx}-{op_idx}"

                    outgoing = store.get_outgoing_links(node_id)
                    assert any(e.target_id == target_id for e in outgoing)

                    incoming = store.get_incoming_backlinks(target_id)
                    assert any(e.source_id == node_id for e in incoming)
            except Exception as exc:
                errors.append(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=thread_count) as executor:
            futures = [executor.submit(db_worker, i) for i in range(thread_count)]
            concurrent.futures.wait(futures)

        assert not errors, f"SQLiteGraphStore concurrency errors: {errors}"

        # Verify total node count matches expected insertions
        total_nodes = store.count_nodes()
        assert total_nodes == thread_count * ops_per_thread
        store.close()

    def test_concurrent_lance_vector_store(self, tmp_path: Path) -> None:
        """
        Verify LanceVectorStore handles concurrent upsert, search, and retrieval
        operations across multiple threads without crashes or race conditions.
        """
        db_dir = tmp_path / "concurrent_vectors"
        store = LanceVectorStore(database_dir=db_dir, dimension=384)

        thread_count = 8
        ops_per_thread = 10
        errors: list[Exception] = []

        def vector_worker(worker_idx: int) -> None:
            try:
                for op_idx in range(ops_per_thread):
                    chunk_id = f"chunk-{worker_idx}-{op_idx}"
                    note_path = f"notes/worker_{worker_idx}_note_{op_idx}.md"
                    vec = [float((worker_idx + 1) * 0.01)] * 384

                    record = ChunkRecord(
                        id=chunk_id,
                        note_path=note_path,
                        header_path=f"Section {op_idx}",
                        content=f"Worker {worker_idx} content iteration {op_idx}",
                        vector=vec,
                        tags=["concurrency", f"worker_{worker_idx}"],
                        status="draft",
                        mtime=2000.0 + op_idx,
                    )

                    # Upsert
                    inserted = store.upsert_note_chunks(note_path, [record])
                    assert inserted == 1

                    # Get by ID
                    fetched = store.get_by_id(chunk_id)
                    assert fetched is not None
                    assert fetched.id == chunk_id

                    # Get by note path
                    note_chunks = store.get_by_note_path(note_path)
                    assert len(note_chunks) == 1
                    assert note_chunks[0].id == chunk_id

                    # Search
                    query_vec = [0.01] * 384
                    hits = store.search(query_vec, limit=5)
                    assert len(hits) > 0
            except Exception as exc:
                errors.append(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=thread_count) as executor:
            futures = [executor.submit(vector_worker, i) for i in range(thread_count)]
            concurrent.futures.wait(futures)

        assert not errors, f"LanceVectorStore concurrency errors: {errors}"
        assert store.count() == thread_count * ops_per_thread
