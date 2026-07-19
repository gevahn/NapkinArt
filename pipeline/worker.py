from __future__ import annotations

import itertools
import heapq
import queue
import threading
import uuid
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Iterable


class TaskPriority(IntEnum):
    IMMEDIATE = 0
    CHAPTER = 1
    PROJECT = 2


@dataclass
class WorkerTask:
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    priority: TaskPriority = TaskPriority.PROJECT
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    description: str = ""


@dataclass
class WorkerResult:
    task_id: str
    kind: str
    payload: Any = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(order=True)
class _QueuedTask:
    priority: int
    sequence: int
    task: WorkerTask = field(compare=False)


TaskHandler = Callable[[WorkerTask], Any]


class BackgroundWorker:
    def __init__(self, handler: TaskHandler) -> None:
        self._handler = handler
        self._tasks: queue.PriorityQueue[_QueuedTask] = queue.PriorityQueue()
        self._results: queue.Queue[WorkerResult] = queue.Queue()
        self._sequence = itertools.count()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_task: WorkerTask | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(
        self,
        wait: bool = True,
        cancel_pending: bool = False,
        timeout_seconds: float | None = 5.0,
    ) -> None:
        if cancel_pending:
            self.cancel_pending()
        self._stop_event.set()
        thread = self._thread
        if wait and thread and thread.is_alive():
            thread.join(timeout=timeout_seconds)

    def submit(self, task: WorkerTask) -> str:
        self._tasks.put(_QueuedTask(int(task.priority), next(self._sequence), task))
        return task.task_id

    def drain_results(self) -> list[WorkerResult]:
        results: list[WorkerResult] = []
        while True:
            try:
                results.append(self._results.get_nowait())
            except queue.Empty:
                break
        return results

    def pending_count(self) -> int:
        return self._tasks.qsize()

    def cancel_pending(
        self,
        task_ids: Iterable[str] | None = None,
        kind: str | None = None,
    ) -> list[WorkerTask]:
        wanted_ids = set(task_ids) if task_ids is not None else None
        canceled: list[WorkerTask] = []
        with self._tasks.mutex:
            remaining: list[_QueuedTask] = []
            for queued in self._tasks.queue:
                task = queued.task
                matches_id = wanted_ids is None or task.task_id in wanted_ids
                matches_kind = kind is None or task.kind == kind
                if matches_id and matches_kind:
                    canceled.append(task)
                else:
                    remaining.append(queued)
            if not canceled:
                return []
            self._tasks.queue.clear()
            self._tasks.queue.extend(remaining)
            heapq.heapify(self._tasks.queue)
            self._tasks.unfinished_tasks = max(0, self._tasks.unfinished_tasks - len(canceled))
            if self._tasks.unfinished_tasks == 0:
                self._tasks.all_tasks_done.notify_all()
        return canceled

    def active_task(self) -> WorkerTask | None:
        with self._lock:
            return self._active_task

    def is_running(self) -> bool:
        thread = self._thread
        return bool(thread and thread.is_alive())

    def _run(self) -> None:
        while not self._stop_event.is_set() or not self._tasks.empty():
            try:
                queued = self._tasks.get(timeout=0.05)
            except queue.Empty:
                continue
            task = queued.task
            with self._lock:
                self._active_task = task
            try:
                payload = self._handler(task)
                self._results.put(WorkerResult(task_id=task.task_id, kind=task.kind, payload=payload))
            except Exception as exc:
                self._results.put(WorkerResult(task_id=task.task_id, kind=task.kind, error=str(exc)))
            finally:
                with self._lock:
                    self._active_task = None
                self._tasks.task_done()
