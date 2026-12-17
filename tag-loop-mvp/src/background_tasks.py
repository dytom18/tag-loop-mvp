"""In-process job execution and recent status snapshots for the workbench."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import islice
from threading import Lock
from uuid import uuid4


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BackgroundTaskManager:
    """Keep all active jobs and a bounded history of recently finished jobs."""

    COMPLETED_LIMIT = 256

    def __init__(self, max_workers: int = 1):
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tagloop-task")
        self.lock = Lock()
        self.tasks: dict[str, dict] = {}
        self.futures: dict[str, Future] = {}
        self.finished: deque[str] = deque()

    def submit(self, kind: str, label: str, callback) -> dict:
        task_id = uuid4().hex[:12]
        task = {
            "id": task_id, "kind": kind, "label": label, "status": "queued", "progress": 0,
            "result": None, "error": None, "created_at": _timestamp(),
            "started_at": None, "finished_at": None,
        }
        with self.lock:
            self.tasks[task_id] = task
            self.futures[task_id] = self.executor.submit(self._run, task_id, callback)
            return dict(task)

    def _run(self, task_id: str, callback) -> None:
        with self.lock:
            task = self.tasks[task_id]
            task.update(status="running", progress=10, started_at=_timestamp())
        try:
            result = callback()
        except Exception as exc:
            outcome = {"status": "failed", "error": str(exc)}
        else:
            outcome = {"status": "completed", "progress": 100, "result": result}
        with self.lock:
            task.update(outcome, finished_at=_timestamp())
            self.futures.pop(task_id, None)
            self.finished.append(task_id)
            if len(self.finished) > self.COMPLETED_LIMIT:
                self.tasks.pop(self.finished.popleft())

    def get(self, task_id: str) -> dict | None:
        with self.lock:
            task = self.tasks.get(task_id)
            return dict(task) if task else None

    def list(self, limit: int = 20) -> list[dict]:
        with self.lock:
            return [dict(task) for task in islice(reversed(self.tasks.values()), max(1, min(limit, 100)))]

    def wait(self, task_id: str, timeout: float = 300.0) -> dict | None:
        with self.lock:
            future = self.futures.get(task_id)
        if future is not None:
            future.result(timeout=timeout)
        return self.get(task_id)
