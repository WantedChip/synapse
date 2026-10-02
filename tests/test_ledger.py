"""Unit tests for append-only session ledger, schema validation, and auto-rotation."""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest

from synapse.ledger import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_EVENTS,
    FileLock,
    LedgerEvent,
    LedgerManager,
    default_utc_timestamp,
    sanitize_parameters,
)


def test_ledger_event_default_fields() -> None:
    """Verify default factories for event_id, timestamp, parameters, and optional fields."""
    assert default_utc_timestamp().endswith("Z")

    event = LedgerEvent(
        agent_id="claude-code",
        session_id="sess_1234",
        tool_name="capture_thought",
    )

    assert isinstance(event.event_id, str)
    # Check that event_id is a valid UUID
    uuid_obj = uuid.UUID(event.event_id)
    assert uuid_obj.version == 4

    assert isinstance(event.timestamp, str)
    assert event.timestamp.endswith("Z")
    assert event.agent_id == "claude-code"
    assert event.session_id == "sess_1234"
    assert event.tool_name == "capture_thought"
    assert event.parameters == {}
    assert event.result_summary == ""
    assert event.diff_preview is None


def test_ledger_event_explicit_fields() -> None:
    """Verify explicit parameters, datetime normalization, and diff previews."""
    custom_uuid = str(uuid.uuid4())
    dt = datetime(2026, 10, 2, 14, 30, 0, tzinfo=UTC)
    diff = "--- a/test.md\n+++ b/test.md\n@@ -1 +1 @@\n-old\n+new\n"

    event = LedgerEvent(
        timestamp=dt.isoformat(),
        event_id=custom_uuid,
        agent_id="test-agent",
        session_id="sess_custom",
        tool_name="propose_edit",
        parameters={"note_path": "test.md", "content": "hello"},
        result_summary="Staged edit to test.md",
        diff_preview=diff,
    )

    assert event.event_id == custom_uuid
    assert "2026-10-02T14:30:00" in event.timestamp
    assert event.agent_id == "test-agent"
    assert event.session_id == "sess_custom"
    assert event.tool_name == "propose_edit"
    assert event.parameters == {"note_path": "test.md", "content": "hello"}
    assert event.result_summary == "Staged edit to test.md"
    assert event.diff_preview == diff


def test_ledger_event_json_serialization() -> None:
    """Verify JSON round-trip serialization and single-line representation in JSONL."""
    diff = "--- a/note.md\n+++ b/note.md\n@@ -1,3 +1,3 @@\n-line 1\n+line 1 updated\n"
    event = LedgerEvent(
        agent_id="agent-007",
        session_id="sess_secret",
        tool_name="propose_edit",
        parameters={"path": "note.md", "count": 42},
        result_summary="Success",
        diff_preview=diff,
    )

    json_str = event.model_dump_json()
    # Ensure JSON string is on a single physical line (no unescaped newlines)
    assert "\n" not in json_str

    # Verify round-trip deserialization
    reconstructed = LedgerEvent.model_validate_json(json_str)
    assert reconstructed.event_id == event.event_id
    assert reconstructed.timestamp == event.timestamp
    assert reconstructed.agent_id == event.agent_id
    assert reconstructed.session_id == event.session_id
    assert reconstructed.tool_name == event.tool_name
    assert reconstructed.parameters == event.parameters
    assert reconstructed.result_summary == event.result_summary
    assert reconstructed.diff_preview == event.diff_preview


def test_parameter_sanitization() -> None:
    """Verify that sensitive keys are redacted and large text/complex objects handled."""
    raw_params = {
        "api_key": "sk-1234567890abcdef",
        "secret_token": "shhh-dont-tell",
        "authorization": "Bearer token123",
        "user_password": "supersecretpassword",
        "normal_field": "regular content",
        "nested": {
            "auth": "secret_auth",
            "safe": 123,
        },
        "list_items": [
            {"token": "redact-me", "name": "item1"},
            "regular string",
            Path("/path/to/vault"),
        ],
        "long_string": "x" * 15_000,
        "date": datetime(2026, 10, 2, 12, 0, 0, tzinfo=UTC),
    }

    sanitized = sanitize_parameters(raw_params, max_str_len=100)

    assert sanitized["api_key"] == "[REDACTED]"
    assert sanitized["secret_token"] == "[REDACTED]"
    assert sanitized["authorization"] == "[REDACTED]"
    assert sanitized["user_password"] == "[REDACTED]"
    assert sanitized["normal_field"] == "regular content"
    assert sanitized["nested"]["auth"] == "[REDACTED]"
    assert sanitized["nested"]["safe"] == 123
    assert sanitized["list_items"][0]["token"] == "[REDACTED]"
    assert sanitized["list_items"][0]["name"] == "item1"
    assert sanitized["list_items"][1] == "regular string"
    assert isinstance(sanitized["list_items"][2], str)
    assert "[truncated, total 15000 chars]" in sanitized["long_string"]
    assert len(sanitized["long_string"]) < 200

    # Ensure sanitized dict is 100% JSON-serializable
    json_bytes = json.dumps(sanitized)
    assert isinstance(json_bytes, str)


def test_ledger_manager_initialization(tmp_path: Path) -> None:
    """Verify LedgerManager path resolution and defaults."""
    # Custom file path
    custom_file = tmp_path / "custom" / "ledger.jsonl"
    manager1 = LedgerManager(
        file_path=custom_file,
        max_bytes=1024,
        max_events=100,
    )
    assert manager1.file_path == custom_file.resolve()
    assert manager1.max_bytes == 1024
    assert manager1.max_events == 100
    assert manager1.lock_path == custom_file.with_name("ledger.lock").resolve()

    # Directory path passed
    dir_path = tmp_path / "somedir"
    dir_path.mkdir()
    manager2 = LedgerManager(file_path=dir_path)
    assert manager2.file_path == (dir_path / "ledger.jsonl").resolve()

    # Default thresholds
    manager3 = LedgerManager(file_path=tmp_path / "test.jsonl")
    assert manager3.max_bytes == DEFAULT_MAX_BYTES
    assert manager3.max_events == DEFAULT_MAX_EVENTS


def test_ledger_append_and_record(tmp_path: Path) -> None:
    """Verify append and record operations generate valid on-disk JSONL lines."""
    ledger_path = tmp_path / "ledger.jsonl"
    manager = LedgerManager(file_path=ledger_path)

    # 1. Append LedgerEvent instance
    e1 = LedgerEvent(
        agent_id="agent-1",
        session_id="sess-1",
        tool_name="search_vault",
        parameters={"query": "neural networks"},
        result_summary="Found 3 notes",
    )
    res1 = manager.append(e1)
    assert res1.event_id == e1.event_id

    # 2. Append dictionary
    e2_dict = {
        "agent_id": "agent-1",
        "session_id": "sess-1",
        "tool_name": "get_note",
        "parameters": {"path": "Neural.md"},
        "result_summary": "Read note",
    }
    res2 = manager.append(e2_dict)
    assert res2.agent_id == "agent-1"
    assert res2.tool_name == "get_note"

    # 3. Use record() helper
    res3 = manager.record(
        agent_id="agent-2",
        session_id="sess-2",
        tool_name="capture_thought",
        parameters={"content": "New insight"},
        result_summary="Staged thought",
        diff_preview="--- a/thought.md\n+++ b/thought.md\n",
    )
    assert res3.agent_id == "agent-2"
    assert res3.diff_preview is not None

    # Verify physical file on disk
    assert ledger_path.exists()
    lines = [
        line.strip()
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 3

    # Verify each line parses to LedgerEvent
    parsed_events = [LedgerEvent.model_validate_json(line) for line in lines]
    assert parsed_events[0].tool_name == "search_vault"
    assert parsed_events[1].tool_name == "get_note"
    assert parsed_events[2].tool_name == "capture_thought"


def test_get_events_filtering(tmp_path: Path) -> None:
    """Verify querying events by agent_id and session_id filters."""
    ledger_path = tmp_path / "ledger.jsonl"
    manager = LedgerManager(file_path=ledger_path)

    manager.record(agent_id="agent-alpha", session_id="sess-1", tool_name="tool_a")
    manager.record(agent_id="agent-alpha", session_id="sess-2", tool_name="tool_b")
    manager.record(agent_id="agent-beta", session_id="sess-1", tool_name="tool_c")
    manager.record(agent_id="agent-beta", session_id="sess-3", tool_name="tool_d")

    # Query all
    all_events = manager.get_events()
    assert len(all_events) == 4

    # Filter by agent_id
    alpha_events = manager.get_events(agent_id="agent-alpha")
    assert len(alpha_events) == 2
    assert all(e.agent_id == "agent-alpha" for e in alpha_events)

    beta_events = manager.get_events(agent_id="agent-beta")
    assert len(beta_events) == 2
    assert all(e.agent_id == "agent-beta" for e in beta_events)

    # Filter by session_id
    sess1_events = manager.get_events(session_id="sess-1")
    assert len(sess1_events) == 2
    assert {e.tool_name for e in sess1_events} == {"tool_a", "tool_c"}

    sess2_events = manager.get_events(session_id="sess-2")
    assert len(sess2_events) == 1
    assert sess2_events[0].tool_name == "tool_b"

    # Filter by both agent_id and session_id
    combo_events = manager.get_events(agent_id="agent-alpha", session_id="sess-1")
    assert len(combo_events) == 1
    assert combo_events[0].tool_name == "tool_a"

    # Non-matching filters return empty list
    assert manager.get_events(agent_id="nonexistent") == []
    assert manager.get_events(session_id="nonexistent") == []

    # Non-existent ledger file returns empty list
    empty_manager = LedgerManager(file_path=tmp_path / "missing.jsonl")
    assert empty_manager.get_events() == []


def test_get_events_limit_and_ordering(tmp_path: Path) -> None:
    """Verify limit parameter, chronological ordering, and reverse querying."""
    ledger_path = tmp_path / "ledger.jsonl"
    manager = LedgerManager(file_path=ledger_path)

    for i in range(10):
        manager.record(
            agent_id="worker",
            session_id="sess-batch",
            tool_name=f"step_{i}",
            result_summary=f"Result {i}",
        )

    # Default limit=50 returns all 10
    events_all = manager.get_events()
    assert len(events_all) == 10
    assert events_all[0].tool_name == "step_0"
    assert events_all[-1].tool_name == "step_9"

    # limit=4 in chronological order (oldest first)
    events_limit = manager.get_events(limit=4)
    assert len(events_limit) == 4
    assert [e.tool_name for e in events_limit] == ["step_0", "step_1", "step_2", "step_3"]

    # limit=4 in reverse order (newest first)
    events_rev = manager.get_events(limit=4, reverse=True)
    assert len(events_rev) == 4
    assert [e.tool_name for e in events_rev] == ["step_9", "step_8", "step_7", "step_6"]

    # get_latest_events returns latest limit in chronological order
    latest = manager.get_latest_events(limit=4)
    assert len(latest) == 4
    assert [e.tool_name for e in latest] == ["step_6", "step_7", "step_8", "step_9"]

    # Unlimited query with limit=None or limit=0
    assert len(manager.get_events(limit=None)) == 10
    assert len(manager.get_events(limit=0)) == 10


def test_rotation_triggered_by_size_limit(tmp_path: Path) -> None:
    """Verify auto-rotation and gzip compression when file size exceeds max_bytes."""
    ledger_path = tmp_path / "ledger.jsonl"
    # Small limit ~300 bytes (each event is ~150 bytes)
    manager = LedgerManager(file_path=ledger_path, max_bytes=350)

    # Append event 1 (~150 bytes) -> no rotation
    manager.record(agent_id="bot", session_id="s1", tool_name="action_1")
    assert len(manager.get_archived_files()) == 0
    assert ledger_path.exists()
    assert ledger_path.stat().st_size > 0

    # Append event 2 (~300 bytes) -> no rotation yet
    manager.record(agent_id="bot", session_id="s1", tool_name="action_2")

    # Append event 3 -> now size exceeds 350 bytes -> rotation triggered!
    manager.record(agent_id="bot", session_id="s1", tool_name="action_3")

    archives = manager.get_archived_files()
    assert len(archives) >= 1
    archive_path = archives[0]
    assert archive_path.name.endswith(".jsonl.gz")
    assert archive_path.stat().st_size > 0

    # Verify uncompressed temporary archive was removed
    uncompressed_tmp = archive_path.with_suffix("")
    assert not uncompressed_tmp.exists()

    # Verify fresh ledger.jsonl was opened
    assert ledger_path.exists()

    # Decompress archive and verify events intact
    with gzip.open(archive_path, "rt", encoding="utf-8") as gz_f:
        archived_lines = [line.strip() for line in gz_f if line.strip()]

    archived_events = [LedgerEvent.model_validate_json(line) for line in archived_lines]
    assert len(archived_events) >= 2
    assert archived_events[0].tool_name == "action_1"
    assert archived_events[1].tool_name == "action_2"

    # Verify querying with include_archived=True returns all events without drops
    all_events = manager.get_events(include_archived=True, limit=100)
    assert len(all_events) == 3
    tool_names = [e.tool_name for e in all_events]
    assert "action_1" in tool_names
    assert "action_2" in tool_names
    assert "action_3" in tool_names


def test_rotation_triggered_by_event_count(tmp_path: Path) -> None:
    """Verify auto-rotation when event count exceeds max_events threshold."""
    ledger_path = tmp_path / "ledger.jsonl"
    # Rotate every 3 events
    manager = LedgerManager(file_path=ledger_path, max_events=3)

    for i in range(8):
        manager.record(agent_id="bot", session_id="s1", tool_name=f"event_{i}")

    # 8 events with max_events=3 should produce 2 archived files:
    # Batch 1 (0, 1, 2) archived
    # Batch 2 (3, 4, 5) archived
    # Active file has (6, 7)
    archives = manager.get_archived_files()
    assert len(archives) == 2

    # Query with include_archived=True returns all 8 events in exact sequence
    events = manager.get_events(include_archived=True, limit=50)
    assert len(events) == 8
    for i, event in enumerate(events):
        assert event.tool_name == f"event_{i}"

    # Active file only query
    active_events = manager.get_events(include_archived=False)
    assert len(active_events) == 2
    assert active_events[0].tool_name == "event_6"
    assert active_events[1].tool_name == "event_7"


def test_manual_rotation(tmp_path: Path) -> None:
    """Verify manual rotate() call archives active ledger and opens fresh one."""
    ledger_path = tmp_path / "ledger.jsonl"
    manager = LedgerManager(file_path=ledger_path)

    # Empty ledger rotate returns None
    assert manager.rotate() is None

    # Record events
    manager.record(agent_id="bot", session_id="s1", tool_name="task_a")
    manager.record(agent_id="bot", session_id="s1", tool_name="task_b")

    # Rotate
    archive = manager.rotate(timestamp="20261002-120000")
    assert archive is not None
    assert archive.name == "ledger-20261002-120000.jsonl.gz"
    assert archive.exists()

    # Active ledger should now be empty
    assert manager.get_events() == []

    # Can read from archive
    all_events = manager.get_events(include_archived=True)
    assert len(all_events) == 2
    assert all_events[0].tool_name == "task_a"
    assert all_events[1].tool_name == "task_b"


def test_concurrency_and_thread_safety(tmp_path: Path) -> None:
    """Verify thread-safe concurrent appends from multiple threads without log corruption."""
    ledger_path = tmp_path / "ledger.jsonl"
    manager = LedgerManager(file_path=ledger_path)

    num_threads = 10
    events_per_thread = 25
    total_events = num_threads * events_per_thread

    def worker(worker_id: int) -> list[str]:
        event_ids: list[str] = []
        for i in range(events_per_thread):
            ev = manager.record(
                agent_id=f"worker-{worker_id}",
                session_id=f"sess-{worker_id}",
                tool_name="concurrent_tool",
                parameters={"worker": worker_id, "step": i},
                result_summary=f"Worker {worker_id} step {i}",
            )
            event_ids.append(ev.event_id)
        return event_ids

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(worker, wid) for wid in range(num_threads)]
        all_event_ids: list[str] = []
        for future in concurrent.futures.as_completed(futures):
            all_event_ids.extend(future.result())

    assert len(all_event_ids) == total_events
    # Ensure all UUIDs are unique
    assert len(set(all_event_ids)) == total_events

    # Verify all records exist in file and are valid JSONL
    lines = [
        line.strip()
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == total_events

    parsed_events = [LedgerEvent.model_validate_json(line) for line in lines]
    assert len(parsed_events) == total_events


def test_concurrent_rotation_without_event_loss(tmp_path: Path) -> None:
    """Verify rapid parallel calls triggering auto-rotation preserve 100% of events."""
    ledger_path = tmp_path / "ledger.jsonl"
    # Small event limit triggering frequent rotations under concurrency
    manager = LedgerManager(file_path=ledger_path, max_events=15)

    num_threads = 8
    events_per_thread = 20
    total_events = num_threads * events_per_thread

    def worker(worker_id: int) -> None:
        for i in range(events_per_thread):
            manager.record(
                agent_id=f"worker-{worker_id}",
                session_id="shared-session",
                tool_name="auto_rotate_test",
                parameters={"w": worker_id, "seq": i},
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(worker, wid) for wid in range(num_threads)]
        for future in concurrent.futures.as_completed(futures):
            future.result()

    # Check that multiple archives were produced
    archives = manager.get_archived_files()
    assert len(archives) >= 5

    # Retrieve all events across all archives + active ledger
    all_events = manager.get_events(include_archived=True, limit=total_events + 50)
    assert len(all_events) == total_events
    # Zero events dropped!


def test_file_lock_behavior(tmp_path: Path) -> None:
    """Verify FileLock acquire, release, context manager, and timeout behavior."""
    lock_file = tmp_path / "test.lock"
    lock1 = FileLock(lock_file, timeout=1.0)
    lock2 = FileLock(lock_file, timeout=0.1)

    # 1. Context manager
    with lock1:
        assert lock_file.exists()
        # Contested lock should timeout
        with pytest.raises(TimeoutError):
            lock2.acquire()

    # After exit, lock file should be unlinked
    assert not lock_file.exists()

    # 2. Stale lock breaking
    lock_file.write_text("12345:0.0\n", encoding="utf-8")
    # Set mtime back by 120 seconds
    old_time = time.time() - 120.0
    import os

    os.utime(str(lock_file), (old_time, old_time))

    # Lock with stale_threshold=60 should break stale lock and succeed
    stale_breaker = FileLock(lock_file, stale_threshold=60.0)
    with stale_breaker:
        assert lock_file.exists()


def test_corrupted_line_tolerance(tmp_path: Path) -> None:
    """Verify get_events skips malformed lines gracefully without crashing."""
    ledger_path = tmp_path / "ledger.jsonl"
    manager = LedgerManager(file_path=ledger_path)

    manager.record(agent_id="bot", session_id="s1", tool_name="good_1")

    # Manually append corrupt line
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write("{this is not valid json}\n")
        f.write("\n")  # empty line

    manager.record(agent_id="bot", session_id="s1", tool_name="good_2")

    # Query events should return the 2 good events and skip corrupted line
    events = manager.get_events()
    assert len(events) == 2
    assert events[0].tool_name == "good_1"
    assert events[1].tool_name == "good_2"


def test_clear_ledger(tmp_path: Path) -> None:
    """Verify clear() empties the active ledger file."""
    ledger_path = tmp_path / "ledger.jsonl"
    manager = LedgerManager(file_path=ledger_path)

    manager.record(agent_id="bot", session_id="s1", tool_name="tool_1")
    assert len(manager.get_events()) == 1

    manager.clear()
    assert len(manager.get_events()) == 0
    assert ledger_path.exists()
    assert ledger_path.stat().st_size == 0
