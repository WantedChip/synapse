"""
Append-only JSONL session ledger with automated rotation and gzip compression.

Tracks all agent actions, parameters, tool calls, and diff previews in a thread-safe,
process-safe append-only log located at ~/.synapse/ledger.jsonl.
"""

from __future__ import annotations

import gzip
import logging
import os
import re
import shutil
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger("synapse.ledger")

DEFAULT_MAX_BYTES: int = 100 * 1024 * 1024  # 100 MB
DEFAULT_MAX_EVENTS: int = 50_000
DEFAULT_LEDGER_PATH: Path = Path.home() / ".synapse" / "ledger.jsonl"

SENSITIVE_KEY_PATTERNS: tuple[str, ...] = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "auth",
    "private_key",
    "access_token",
    "credential",
    "credentials",
)


class FileLock:
    """
    Cross-platform advisory file lock using atomic lockfile creation.

    Provides process-safe serialization across multiple processes writing to the same ledger.
    Supports timeout, retry backoff, and stale lock breaking.
    """

    def __init__(
        self,
        lock_path: Path,
        timeout: float = 30.0,
        poll_interval: float = 0.005,
        stale_threshold: float = 60.0,
    ) -> None:
        self.lock_path = lock_path
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.stale_threshold = stale_threshold
        self._fd: int | None = None
        self._acquired: bool = False

    def acquire(self) -> bool:
        """Acquire the lockfile, blocking up to timeout seconds."""
        start_time = time.monotonic()
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                # O_CREAT | O_EXCL is atomic across processes and OSes
                self._fd = os.open(
                    str(self.lock_path),
                    os.O_CREAT | os.O_EXCL | os.O_RDWR,
                )
                try:
                    payload = f"{os.getpid()}:{time.time():.6f}\n"
                    os.write(self._fd, payload.encode("utf-8"))
                except OSError:
                    pass
                self._acquired = True
                return True
            except FileExistsError as err:
                # Check for stale lock
                try:
                    mtime = os.path.getmtime(self.lock_path)
                    if (time.time() - mtime) > self.stale_threshold:
                        try:
                            os.unlink(self.lock_path)
                            continue
                        except OSError:
                            pass
                except OSError:
                    pass

                if (time.monotonic() - start_time) >= self.timeout:
                    raise TimeoutError(
                        f"Timed out after {self.timeout}s waiting to acquire "
                        f"file lock: {self.lock_path}"
                    ) from err
                time.sleep(self.poll_interval)

    def release(self) -> None:
        """Release the lockfile and clean up resources."""
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._acquired:
            try:
                if self.lock_path.exists():
                    os.unlink(self.lock_path)
            except OSError:
                pass
            self._acquired = False

    def __enter__(self) -> FileLock:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.release()


def _sanitize_val(val: Any) -> Any:
    if val is None or isinstance(val, (int, float, bool)):
        return val
    if isinstance(val, datetime):
        return val.isoformat()
    if isinstance(val, Path):
        return str(val)
    if hasattr(val, "model_dump"):
        return sanitize_parameters(val.model_dump())
    return str(val)


def sanitize_parameters(
    params: dict[str, Any],
    max_str_len: int = 10_000,
) -> dict[str, Any]:
    """
    Sanitize parameter dictionary by redacting sensitive keys and bounding string lengths.

    Guarantees that input parameter dictionaries are strictly JSON-serializable.
    """
    if not isinstance(params, dict):
        return {"value": str(params)}

    sanitized: dict[str, Any] = {}
    for k, v in params.items():
        key_str = str(k)
        key_lower = key_str.lower().replace("-", "_")
        if any(pat in key_lower for pat in SENSITIVE_KEY_PATTERNS):
            sanitized[key_str] = "[REDACTED]"
        elif isinstance(v, dict):
            sanitized[key_str] = sanitize_parameters(v, max_str_len=max_str_len)
        elif isinstance(v, (list, tuple, set)):
            sanitized[key_str] = [
                sanitize_parameters(item, max_str_len=max_str_len)
                if isinstance(item, dict)
                else (
                    item[:max_str_len] + f"... [truncated, total {len(item)} chars]"
                    if isinstance(item, str) and len(item) > max_str_len
                    else _sanitize_val(item)
                )
                for item in v
            ]
        elif isinstance(v, str):
            if len(v) > max_str_len:
                sanitized[key_str] = v[:max_str_len] + f"... [truncated, total {len(v)} chars]"
            else:
                sanitized[key_str] = v
        else:
            sanitized[key_str] = _sanitize_val(v)
    return sanitized


def default_utc_timestamp() -> str:
    """Return ISO 8601 UTC timestamp string with Z suffix."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class LedgerEvent(BaseModel):
    """
    Structured event record in the append-only session ledger.

    Captures timestamp, event UUID, agent and session identifiers, invoked tool,
    sanitized parameters, result summary, and optional diff previews.
    """

    model_config = ConfigDict(extra="ignore")

    timestamp: str = Field(default_factory=default_utc_timestamp)
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str
    session_id: str
    tool_name: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    result_summary: str = ""
    diff_preview: str | None = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp(cls, v: Any) -> str:
        if v is None or (isinstance(v, str) and not v.strip()):
            return default_utc_timestamp()
        if isinstance(v, datetime):
            dt_val: datetime = v
            if dt_val.tzinfo is None:
                dt_val = dt_val.replace(tzinfo=UTC)
            else:
                dt_val = dt_val.astimezone(UTC)
            return dt_val.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        if isinstance(v, str):
            s = v.strip()
            try:
                dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                else:
                    dt = dt.astimezone(UTC)
                return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            except Exception:
                return s
        return str(v)

    @field_validator("event_id", mode="before")
    @classmethod
    def validate_event_id(cls, v: Any) -> str:
        if v is None or not str(v).strip():
            return str(uuid.uuid4())
        return str(v).strip()

    @field_validator("parameters", mode="before")
    @classmethod
    def validate_parameters(cls, v: Any) -> dict[str, Any]:
        if v is None:
            return {}
        if not isinstance(v, dict):
            return {"value": str(v)}
        return sanitize_parameters(v)

    @field_validator("result_summary", mode="before")
    @classmethod
    def validate_result_summary(cls, v: Any) -> str:
        if v is None:
            return ""
        return str(v)


class LedgerManager:
    """
    Thread-safe, append-only JSONL session ledger with auto-rotation and gzip compression.

    Default file location: ~/.synapse/ledger.jsonl
    Automatic rotation triggers when file exceeds max_bytes (default 100MB)
    or max_events (default 50,000 events).
    """

    def __init__(
        self,
        file_path: Path | str | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_events: int = DEFAULT_MAX_EVENTS,
        lock_timeout: float = 30.0,
    ) -> None:
        if file_path is None:
            self.file_path = DEFAULT_LEDGER_PATH.expanduser().resolve()
        else:
            p = Path(file_path).expanduser().resolve()
            if p.is_dir():
                self.file_path = p / "ledger.jsonl"
            else:
                self.file_path = p

        self.max_bytes = max_bytes
        self.max_events = max_events
        self.lock_timeout = lock_timeout

        self.lock_path = self.file_path.with_name(f"{self.file_path.stem}.lock")
        self._thread_lock = threading.RLock()
        self._file_lock = FileLock(self.lock_path, timeout=lock_timeout)

        self._event_count: int | None = None
        self._last_size: int = 0

    def _should_rotate_locked(self) -> bool:
        if not self.file_path.exists():
            return False
        try:
            size = self.file_path.stat().st_size
        except OSError:
            return False
        if size == 0:
            return False
        if size >= self.max_bytes:
            return True
        count = self._get_event_count_locked()
        if count >= self.max_events:
            return True
        return False

    def _get_event_count_locked(self) -> int:
        if not self.file_path.exists():
            self._event_count = 0
            self._last_size = 0
            return 0
        try:
            current_size = self.file_path.stat().st_size
        except OSError:
            return 0
        if current_size == 0:
            self._event_count = 0
            self._last_size = 0
            return 0
        if self._event_count is not None and current_size == self._last_size:
            return self._event_count
        count = 0
        try:
            with open(self.file_path, "rb") as f:
                count = sum(1 for line in f if line.strip())
        except OSError:
            count = 0
        self._event_count = count
        self._last_size = current_size
        return count

    def _rotate_locked(self, timestamp: str | None = None) -> Path | None:
        if not self.file_path.exists() or self.file_path.stat().st_size == 0:
            return None

        now = datetime.now(UTC)
        ts = timestamp or now.strftime("%Y%m%d-%H%M%S")
        parent = self.file_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        base_name = f"{self.file_path.stem}-{ts}"

        target_jsonl = parent / f"{base_name}.jsonl"
        target_gz = parent / f"{base_name}.jsonl.gz"

        counter = 1
        while target_jsonl.exists() or target_gz.exists():
            target_jsonl = parent / f"{base_name}_{counter}.jsonl"
            target_gz = parent / f"{base_name}_{counter}.jsonl.gz"
            counter += 1

        # 1. Rename active ledger to target_jsonl
        os.replace(str(self.file_path), str(target_jsonl))

        # 2. Compress to .jsonl.gz
        try:
            with open(target_jsonl, "rb") as f_in:
                with gzip.open(target_gz, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
        except Exception:
            if target_jsonl.exists() and not self.file_path.exists():
                os.replace(str(target_jsonl), str(self.file_path))
            raise

        # 3. Verify compressed archive exists and remove temporary uncompressed file
        if target_gz.exists() and target_gz.stat().st_size > 0:
            try:
                os.remove(target_jsonl)
            except OSError:
                pass

        # 4. Open fresh ledger.jsonl
        self.file_path.touch(exist_ok=True)
        self._event_count = 0
        self._last_size = 0

        logger.info(
            "Rotated active ledger %s to %s",
            self.file_path.name,
            target_gz.name,
        )
        return target_gz

    def rotate(self, timestamp: str | None = None) -> Path | None:
        """
        Manually trigger log rotation.

        Renames the active file to ledger-{timestamp}.jsonl, compresses to .jsonl.gz,
        and opens a fresh ledger.jsonl. Returns archive path or None if empty.
        """
        with self._thread_lock:
            with self._file_lock:
                return self._rotate_locked(timestamp=timestamp)

    def append(self, event: LedgerEvent | dict[str, Any]) -> LedgerEvent:
        """
        Append an event to the ledger in a thread-safe, process-safe manner.

        Automatically checks file size and event count, triggering rotation
        if configured thresholds are reached or exceeded.
        """
        if isinstance(event, dict):
            event = LedgerEvent(**event)

        line = event.model_dump_json() + "\n"

        with self._thread_lock:
            with self._file_lock:
                # 1. Rotate if file already exceeds limit
                if self._should_rotate_locked():
                    self._rotate_locked()

                # 2. Write event
                self.file_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.file_path, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())

                # 3. Update count and last size
                if self._event_count is not None:
                    self._event_count += 1
                else:
                    self._get_event_count_locked()
                try:
                    self._last_size = self.file_path.stat().st_size
                except OSError:
                    self._last_size = 0

                # 4. Rotate if file now reaches/exceeds limit
                if self._should_rotate_locked():
                    self._rotate_locked()

                return event

    def record(
        self,
        agent_id: str,
        session_id: str,
        tool_name: str,
        parameters: dict[str, Any] | None = None,
        result_summary: str = "",
        diff_preview: str | None = None,
        timestamp: str | None = None,
        event_id: str | None = None,
    ) -> LedgerEvent:
        """Convenience helper to construct and append a LedgerEvent."""
        kwargs: dict[str, Any] = {
            "agent_id": agent_id,
            "session_id": session_id,
            "tool_name": tool_name,
            "parameters": parameters or {},
            "result_summary": result_summary,
            "diff_preview": diff_preview,
        }
        if timestamp is not None:
            kwargs["timestamp"] = timestamp
        if event_id is not None:
            kwargs["event_id"] = event_id
        return self.append(LedgerEvent(**kwargs))

    def get_archived_files(self) -> list[Path]:
        """Return all archived .jsonl.gz files in chronological order."""
        parent = self.file_path.parent
        if not parent.exists():
            return []
        prefix = self.file_path.stem
        archives = list(parent.glob(f"{prefix}-*.jsonl.gz"))
        archives.sort(key=lambda p: p.name)
        return archives

    def _read_file_events(self, path: Path) -> list[LedgerEvent]:
        events: list[LedgerEvent] = []
        if not path.exists():
            return events
        try:
            if path.suffix == ".gz":
                with gzip.open(path, "rt", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            events.append(LedgerEvent.model_validate_json(line))
                        except Exception as e:
                            logger.warning("Corrupted archived ledger entry in %s: %s", path, e)
            else:
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            events.append(LedgerEvent.model_validate_json(line))
                        except Exception as e:
                            logger.warning("Corrupted ledger entry in %s: %s", path, e)
        except OSError as e:
            logger.warning("Could not read ledger file %s: %s", path, e)
        return events

    def get_events(
        self,
        agent_id: str | None = None,
        session_id: str | None = None,
        limit: int | None = 50,
        reverse: bool = False,
        include_archived: bool = False,
    ) -> list[LedgerEvent]:
        """
        Query ledger events filtered by agent_id and session_id.

        Args:
            agent_id: Optional agent identifier filter.
            session_id: Optional session identifier filter.
            limit: Maximum events to return (default 50). Pass None or <= 0 for unlimited.
            reverse: If True, returns events newest-first. Defaults to False (chronological).
            include_archived: If True, searches historical .jsonl.gz archives as well.
        """
        files_to_read: list[Path] = []
        if include_archived:
            archived = self.get_archived_files()
            files_to_read.extend(archived)
        if self.file_path.exists():
            files_to_read.append(self.file_path)

        if not files_to_read:
            return []

        all_matching: list[LedgerEvent] = []

        if reverse:
            # Newest-first: files newest-to-oldest, lines in reverse
            for file_path in reversed(files_to_read):
                file_events = self._read_file_events(file_path)
                for event in reversed(file_events):
                    if agent_id is not None and event.agent_id != agent_id:
                        continue
                    if session_id is not None and event.session_id != session_id:
                        continue
                    all_matching.append(event)
                    if limit is not None and limit > 0 and len(all_matching) >= limit:
                        return all_matching
            return all_matching
        else:
            # Chronological: files oldest-to-newest, lines in order
            for file_path in files_to_read:
                file_events = self._read_file_events(file_path)
                for event in file_events:
                    if agent_id is not None and event.agent_id != agent_id:
                        continue
                    if session_id is not None and event.session_id != session_id:
                        continue
                    all_matching.append(event)
                    if limit is not None and limit > 0 and len(all_matching) >= limit:
                        return all_matching
            return all_matching

    def get_latest_events(
        self,
        agent_id: str | None = None,
        session_id: str | None = None,
        limit: int = 50,
        chronological: bool = True,
        include_archived: bool = False,
    ) -> list[LedgerEvent]:
        """
        Return the most recent `limit` events.

        If chronological is True, orders them chronologically (oldest to newest
        among the latest limit).
        """
        events = self.get_events(
            agent_id=agent_id,
            session_id=session_id,
            limit=limit,
            reverse=True,
            include_archived=include_archived,
        )
        if chronological:
            events.reverse()
        return events

    def clear(self) -> None:
        """Clear active ledger file (primarily for test cleanup)."""
        with self._thread_lock:
            with self._file_lock:
                if self.file_path.exists():
                    self.file_path.write_text("", encoding="utf-8")
                self._event_count = 0
                self._last_size = 0

    def prune(
        self,
        older_than: str | int | float | timedelta = "30d",
        dry_run: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """
        Compresses and removes session ledger event records older than the specified
        retention window.

        Args:
            older_than: Retention window specification (e.g. '30d', '7d', '24h').
            dry_run: If True, evaluates pruning without modifying files on disk.
            now: Optional reference datetime for deterministic testing.

        Returns:
            Dictionary with prune statistics:
            {
                "older_than": str(older_than),
                "cutoff_timestamp": cutoff_iso,
                "events_pruned": int,
                "events_retained": int,
                "files_removed": int,
                "archives_updated": int,
                "bytes_freed": int,
                "dry_run": bool,
            }
        """
        ref_time = now or datetime.now(UTC)
        if ref_time.tzinfo is None:
            ref_time = ref_time.replace(tzinfo=UTC)
        else:
            ref_time = ref_time.astimezone(UTC)

        delta = parse_retention_window(older_than)
        cutoff_dt = ref_time - delta
        cutoff_iso = cutoff_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        total_events_pruned = 0
        total_events_retained = 0
        total_files_removed = 0
        total_archives_updated = 0
        total_bytes_freed = 0

        with self._thread_lock:
            with self._file_lock:
                # 1. First, compress any uncompressed archived jsonl files
                parent = self.file_path.parent
                if parent.exists():
                    prefix = self.file_path.stem
                    for uncompressed_archive in list(parent.glob(f"{prefix}-*.jsonl")):
                        gz_target = uncompressed_archive.with_suffix(".jsonl.gz")
                        if not dry_run:
                            try:
                                with open(uncompressed_archive, "rb") as f_in:
                                    with gzip.open(gz_target, "wb") as f_out:
                                        shutil.copyfileobj(f_in, f_out)
                                uncompressed_archive.unlink()
                            except Exception as err:
                                logger.warning(
                                    "Could not compress dangling archive %s: %s",
                                    uncompressed_archive,
                                    err,
                                )

                # 2. Inspect all archived .jsonl.gz files
                for archive_path in self.get_archived_files():
                    if not archive_path.exists():
                        continue
                    try:
                        orig_size = archive_path.stat().st_size
                    except OSError:
                        orig_size = 0

                    events = self._read_file_events(archive_path)
                    retained_events: list[LedgerEvent] = []
                    pruned_events: list[LedgerEvent] = []

                    for ev in events:
                        try:
                            ev_dt = datetime.fromisoformat(ev.timestamp.replace("Z", "+00:00"))
                            if ev_dt.tzinfo is None:
                                ev_dt = ev_dt.replace(tzinfo=UTC)
                            else:
                                ev_dt = ev_dt.astimezone(UTC)
                        except Exception:
                            ev_dt = ref_time

                        if ev_dt < cutoff_dt:
                            pruned_events.append(ev)
                        else:
                            retained_events.append(ev)

                    if pruned_events:
                        total_events_pruned += len(pruned_events)
                        if not dry_run:
                            if not retained_events:
                                try:
                                    archive_path.unlink()
                                    total_files_removed += 1
                                    total_bytes_freed += orig_size
                                except OSError as e:
                                    logger.warning(
                                        "Could not delete expired archive %s: %s",
                                        archive_path,
                                        e,
                                    )
                            else:
                                try:
                                    with gzip.open(archive_path, "wt", encoding="utf-8") as f_out:
                                        for ev in retained_events:
                                            f_out.write(ev.model_dump_json() + "\n")
                                    new_size = archive_path.stat().st_size
                                    total_archives_updated += 1
                                    if orig_size > new_size:
                                        total_bytes_freed += orig_size - new_size
                                except Exception as e:
                                    logger.warning(
                                        "Could not rewrite archive %s: %s",
                                        archive_path,
                                        e,
                                    )
                        else:
                            if not retained_events:
                                total_files_removed += 1
                                total_bytes_freed += orig_size
                            else:
                                total_archives_updated += 1

                    total_events_retained += len(retained_events)

                # 3. Inspect active ledger.jsonl
                if self.file_path.exists():
                    try:
                        orig_active_size = self.file_path.stat().st_size
                    except OSError:
                        orig_active_size = 0

                    active_events = self._read_file_events(self.file_path)
                    active_retained: list[LedgerEvent] = []
                    active_pruned: list[LedgerEvent] = []

                    for ev in active_events:
                        try:
                            ev_dt = datetime.fromisoformat(ev.timestamp.replace("Z", "+00:00"))
                            if ev_dt.tzinfo is None:
                                ev_dt = ev_dt.replace(tzinfo=UTC)
                            else:
                                ev_dt = ev_dt.astimezone(UTC)
                        except Exception:
                            ev_dt = ref_time

                        if ev_dt < cutoff_dt:
                            active_pruned.append(ev)
                        else:
                            active_retained.append(ev)

                    if active_pruned:
                        total_events_pruned += len(active_pruned)
                        if not dry_run:
                            with open(self.file_path, "w", encoding="utf-8") as f:
                                for ev in active_retained:
                                    f.write(ev.model_dump_json() + "\n")
                            try:
                                new_active_size = self.file_path.stat().st_size
                            except OSError:
                                new_active_size = 0
                            if orig_active_size > new_active_size:
                                total_bytes_freed += orig_active_size - new_active_size
                            self._event_count = len(active_retained)
                            self._last_size = new_active_size

                    total_events_retained += len(active_retained)

        return {
            "older_than": str(older_than),
            "cutoff_timestamp": cutoff_iso,
            "events_pruned": total_events_pruned,
            "events_retained": total_events_retained,
            "files_removed": total_files_removed,
            "archives_updated": total_archives_updated,
            "bytes_freed": total_bytes_freed,
            "dry_run": dry_run,
        }


def parse_retention_window(older_than: str | int | float | timedelta) -> timedelta:
    """
    Parse a retention window string or duration into a datetime.timedelta.

    Supported formats:
        - "30d" / "30days" -> 30 days
        - "2w" / "2weeks" -> 14 days
        - "24h" / "24hours" -> 24 hours
        - "60m" / "60minutes" -> 60 minutes
        - 30 / "30" -> 30 days (default numeric unit is days)
    """
    if isinstance(older_than, timedelta):
        return older_than
    if isinstance(older_than, (int, float)):
        return timedelta(days=float(older_than))

    s = str(older_than).strip().lower()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([a-z]*)$", s)
    if not m:
        raise ValueError(
            f"Invalid retention window format: '{older_than}'. Expected e.g. '30d', '7d', '24h'."
        )

    val = float(m.group(1))
    unit = m.group(2)

    if unit in ("", "d", "day", "days"):
        return timedelta(days=val)
    elif unit in ("w", "week", "weeks"):
        return timedelta(weeks=val)
    elif unit in ("h", "hr", "hrs", "hour", "hours"):
        return timedelta(hours=val)
    elif unit in ("m", "min", "mins", "minute", "minutes"):
        return timedelta(minutes=val)
    elif unit in ("s", "sec", "secs", "second", "seconds"):
        return timedelta(seconds=val)
    else:
        raise ValueError(f"Unknown time unit '{unit}' in retention window: '{older_than}'")
