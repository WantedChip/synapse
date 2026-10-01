"""Watchdog filesystem watcher and debounced event queue for Obsidian vault changes."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from watchdog.events import (
    FileSystemEvent,
    FileSystemEventHandler,
)
from watchdog.observers import Observer

from synapse.indexer.pipeline import IndexingPipeline, is_ignored_path
from synapse.storage.graph_store import _normalize_path

logger = logging.getLogger(__name__)

DEFAULT_DEBOUNCE_INTERVAL = 0.5  # 500 milliseconds


class DebounceQueue:
    """
    Thread-safe debounced event queue.

    Coalesces rapid consecutive events on the same file path (e.g. editor autosaves)
    into a single execution after a configurable quiet period.
    """

    def __init__(
        self,
        debounce_interval: float = DEFAULT_DEBOUNCE_INTERVAL,
        callback: Callable[[str, str], Any] | None = None,
    ) -> None:
        """
        Initialize the debounce queue.

        Args:
            debounce_interval: Debounce window in seconds (default: 0.5s / 500ms).
            callback: Function to invoke with (relative_path, action) when debounced.
        """
        self.debounce_interval = debounce_interval
        self.callback = callback
        self._pending: dict[str, tuple[float, str]] = {}  # rel_path -> (due_time, action)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._running = False
        self._worker_thread: threading.Thread | None = None
        self.processed_count: int = 0

    @property
    def is_running(self) -> bool:
        """Return True if the background worker thread is active."""
        return self._running and (
            self._worker_thread is not None and self._worker_thread.is_alive()
        )

    @property
    def pending_count(self) -> int:
        """Return number of items currently pending in the debounce queue."""
        with self._lock:
            return len(self._pending)

    def add(self, rel_path: str, action: str) -> None:
        """
        Queue or coalesce an event for the specified relative note path.

        If an event for this note is already pending, its due time is extended
        by `debounce_interval` from now and the latest action is stored.

        Args:
            rel_path: Normalized vault-relative path.
            action: Action string ('index' or 'delete').
        """
        norm_path = _normalize_path(rel_path)
        now = time.monotonic()
        due_time = now + self.debounce_interval

        with self._cond:
            self._pending[norm_path] = (due_time, action)
            self._cond.notify_all()

    def start(self) -> None:
        """Start the background debounce worker thread."""
        with self._cond:
            if self._running:
                return
            self._running = True
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="SynapseDebounceWorker",
                daemon=True,
            )
            self._worker_thread.start()

    def flush(self) -> None:
        """Synchronously drain and execute all currently pending tasks immediately."""
        items_to_execute: list[tuple[str, str]] = []
        with self._cond:
            for path, (_, action) in self._pending.items():
                items_to_execute.append((path, action))
            self._pending.clear()

        for path, action in items_to_execute:
            try:
                if self.callback:
                    self.callback(path, action)
                with self._lock:
                    self.processed_count += 1
            except Exception as e:
                logger.error(f"Error flushing task for '{path}' ({action}): {e}", exc_info=True)

    def stop(self, flush: bool = False, timeout: float = 5.0) -> None:
        """
        Stop the background debounce worker thread.

        Args:
            flush: If True, execute all pending tasks before terminating.
            timeout: Maximum seconds to wait for worker thread join.
        """
        if flush:
            self.flush()

        with self._cond:
            self._running = False
            self._cond.notify_all()

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
            self._worker_thread = None

    def _worker_loop(self) -> None:
        """Worker thread loop checking for expired debounce timers."""
        while True:
            with self._cond:
                if not self._running:
                    break

                if not self._pending:
                    self._cond.wait()
                    continue

                now = time.monotonic()
                # Find the pending item with the earliest due timestamp
                earliest_path, (earliest_due, earliest_action) = min(
                    self._pending.items(), key=lambda item: item[1][0]
                )

                if now < earliest_due:
                    # Still within debounce interval; sleep until due or new event notifies
                    sleep_time = max(0.001, earliest_due - now)
                    self._cond.wait(timeout=sleep_time)
                    continue

                # Debounce window has elapsed! Remove task from pending queue
                del self._pending[earliest_path]

            # Execute callback outside the lock to prevent reentrancy deadlocks
            try:
                if self.callback:
                    self.callback(earliest_path, earliest_action)
                with self._lock:
                    self.processed_count += 1
            except Exception as e:
                logger.error(
                    f"Error executing debounced task for '{earliest_path}' "
                    f"({earliest_action}): {e}",
                    exc_info=True,
                )


class VaultEventHandler(FileSystemEventHandler):
    """
    Watchdog filesystem event handler translating filesystem mutations into debounced tasks.
    """

    def __init__(self, watcher: VaultWatcher) -> None:
        super().__init__()
        self.watcher = watcher

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        src_path = str(event.src_path)
        self.watcher.handle_event(src_path, action="index")

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        src_path = str(event.src_path)
        self.watcher.handle_event(src_path, action="index")

    def on_deleted(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        src_path = str(event.src_path)
        self.watcher.handle_event(src_path, action="delete")

    def on_moved(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        src_path = str(event.src_path)
        self.watcher.handle_event(src_path, action="delete")

        dest_path = getattr(event, "dest_path", None)
        if dest_path:
            self.watcher.handle_event(str(dest_path), action="index")


class VaultWatcher:
    """
    Filesystem watcher monitoring an Obsidian vault for document additions, edits, and deletions.

    Coordinates Watchdog filesystem events with a debounced queue to coalesce rapid
    autosaves and trigger incremental updates via `IndexingPipeline`.
    """

    def __init__(
        self,
        vault_path: Path | str | None = None,
        pipeline: IndexingPipeline | None = None,
        debounce_interval: float = DEFAULT_DEBOUNCE_INTERVAL,
        ignored_folders: Sequence[str] | None = None,
        on_processed: Callable[[str, str], Any] | None = None,
    ) -> None:
        """
        Initialize the VaultWatcher.

        Args:
            vault_path: Path to the vault root directory (inferred from pipeline if omitted).
            pipeline: Injected IndexingPipeline instance.
            debounce_interval: Quiet window in seconds for coalescing edits (default: 0.5s).
            ignored_folders: List of folder names to ignore.
            on_processed: Optional callback hook invoked after an action completes.
        """
        if pipeline is not None:
            self.pipeline = pipeline
            self.vault_path = Path(vault_path).resolve() if vault_path else pipeline.vault_path
        elif vault_path is not None:
            self.vault_path = Path(vault_path).resolve()
            self.pipeline = IndexingPipeline(vault_path=self.vault_path)
        else:
            self.pipeline = IndexingPipeline()
            self.vault_path = self.pipeline.vault_path

        self.debounce_interval = debounce_interval
        self.ignored_folders = (
            list(ignored_folders)
            if ignored_folders is not None
            else list(self.pipeline.config.ignored_folders)
        )
        self.on_processed = on_processed

        self.queue = DebounceQueue(
            debounce_interval=self.debounce_interval,
            callback=self._process_event,
        )
        self.event_handler = VaultEventHandler(self)
        self.observer: Any = None
        self._is_running = False
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        """Return True if both the watcher observer and debounce queue are active."""
        with self._lock:
            observer_alive = self.observer is not None and self.observer.is_alive()
            return self._is_running and observer_alive

    def to_relative_path(self, full_path: str | Path) -> str | None:
        """
        Convert a filesystem path to a vault-relative path using forward slashes.

        Returns None if the path lies outside the vault directory.
        """
        try:
            resolved_file = Path(full_path).resolve()
            resolved_vault = self.vault_path.resolve()
            rel = resolved_file.relative_to(resolved_vault)
            return _normalize_path(str(rel))
        except (ValueError, RuntimeError):
            # Fallback path string comparison
            p_str = str(full_path).replace("\\", "/").rstrip("/")
            v_str = str(self.vault_path).replace("\\", "/").rstrip("/")
            if p_str.lower().startswith(v_str.lower() + "/"):
                return _normalize_path(p_str[len(v_str) + 1 :])
            return None

    def should_ignore(self, rel_path: str) -> bool:
        """
        Check if a relative path should be ignored.

        Ignores non-markdown files and files inside configured or default ignored directories.
        """
        if not rel_path.lower().endswith(".md"):
            return True

        full_path = self.vault_path / rel_path
        return is_ignored_path(full_path, self.vault_path, self.ignored_folders)

    def handle_event(self, full_path: str | Path, action: str) -> bool:
        """
        Process a raw filesystem event path and enqueue if valid and not ignored.

        Args:
            full_path: Absolute or relative filesystem path.
            action: Action string ('index' or 'delete').

        Returns:
            True if enqueued, False if ignored or outside vault.
        """
        rel_path = self.to_relative_path(full_path)
        if not rel_path:
            return False

        if self.should_ignore(rel_path):
            return False

        self.queue.add(rel_path, action)
        return True

    def _process_event(self, rel_path: str, action: str) -> None:
        """Dispatch a debounced task to the indexing pipeline."""
        try:
            if action == "delete":
                self.pipeline.remove_file(rel_path)
            elif action == "index":
                self.pipeline.index_file(rel_path)

            if self.on_processed:
                self.on_processed(rel_path, action)
        except Exception as e:
            logger.error(f"Error handling debounced {action} on '{rel_path}': {e}", exc_info=True)

    def start(self) -> None:
        """Start the filesystem watcher observer and debounce queue."""
        with self._lock:
            if self._is_running:
                return

            self.queue.start()

            # Observer() returns an observer implementation (e.g. WindowsApiObserver)
            obs: Any = Observer()
            obs.schedule(self.event_handler, path=str(self.vault_path), recursive=True)
            obs.start()
            self.observer = obs
            self._is_running = True
            logger.info(f"VaultWatcher started monitoring: {self.vault_path}")

    def stop(self, flush: bool = False, timeout: float = 5.0) -> None:
        """
        Stop the filesystem watcher and debounce queue.

        Args:
            flush: If True, execute all pending debounced tasks before stopping.
            timeout: Maximum seconds to wait for threads to stop.
        """
        with self._lock:
            if not self._is_running:
                return

            if self.observer is not None:
                try:
                    self.observer.stop()
                    self.observer.join(timeout=timeout)
                except Exception as e:
                    logger.warning(f"Error stopping Watchdog observer: {e}")
                self.observer = None

            self.queue.stop(flush=flush, timeout=timeout)
            self._is_running = False
            logger.info("VaultWatcher stopped.")

    async def astart(self) -> None:
        """Asynchronously start the filesystem watcher."""
        await asyncio.to_thread(self.start)

    async def astop(self, flush: bool = False, timeout: float = 5.0) -> None:
        """Asynchronously stop the filesystem watcher."""
        await asyncio.to_thread(self.stop, flush=flush, timeout=timeout)

    def __enter__(self) -> VaultWatcher:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    async def __aenter__(self) -> VaultWatcher:
        await self.astart()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.astop()


# Canonical aliases
Watcher = VaultWatcher
