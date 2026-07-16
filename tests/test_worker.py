from __future__ import annotations

import time
import unittest

from pipeline.worker import BackgroundWorker, TaskPriority, WorkerTask


def wait_for_results(worker: BackgroundWorker, count: int, timeout: float = 2.0):
    deadline = time.time() + timeout
    results = []
    while time.time() < deadline and len(results) < count:
        results.extend(worker.drain_results())
        if len(results) >= count:
            break
        time.sleep(0.01)
    return results


class BackgroundWorkerTests(unittest.TestCase):
    def test_worker_runs_tasks_by_priority_then_fifo(self) -> None:
        seen: list[str] = []

        def handler(task: WorkerTask) -> str:
            seen.append(task.kind)
            return task.kind.upper()

        worker = BackgroundWorker(handler)
        worker.submit(WorkerTask(kind="project", priority=TaskPriority.PROJECT))
        worker.submit(WorkerTask(kind="immediate-a", priority=TaskPriority.IMMEDIATE))
        worker.submit(WorkerTask(kind="chapter", priority=TaskPriority.CHAPTER))
        worker.submit(WorkerTask(kind="immediate-b", priority=TaskPriority.IMMEDIATE))
        worker.start()

        results = wait_for_results(worker, 4)
        worker.stop()

        self.assertEqual(seen, ["immediate-a", "immediate-b", "chapter", "project"])
        self.assertEqual([result.payload for result in results], ["IMMEDIATE-A", "IMMEDIATE-B", "CHAPTER", "PROJECT"])
        self.assertTrue(all(result.ok for result in results))

    def test_worker_converts_handler_exception_to_result(self) -> None:
        def handler(task: WorkerTask) -> str:
            raise RuntimeError(f"boom: {task.kind}")

        worker = BackgroundWorker(handler)
        task = WorkerTask(kind="explode", priority=TaskPriority.IMMEDIATE)
        worker.submit(task)
        worker.start()

        results = wait_for_results(worker, 1)
        worker.stop()

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].task_id, task.task_id)
        self.assertEqual(results[0].kind, "explode")
        self.assertFalse(results[0].ok)
        self.assertIn("boom: explode", results[0].error)

    def test_worker_cancels_pending_tasks_before_they_run(self) -> None:
        seen: list[str] = []

        def handler(task: WorkerTask) -> str:
            seen.append(task.kind)
            return task.kind

        worker = BackgroundWorker(handler)
        canceled_task = WorkerTask(kind="cancel-me", priority=TaskPriority.IMMEDIATE)
        kept_task = WorkerTask(kind="keep-me", priority=TaskPriority.CHAPTER)
        worker.submit(canceled_task)
        worker.submit(kept_task)

        canceled = worker.cancel_pending(task_ids={canceled_task.task_id})
        worker.start()
        results = wait_for_results(worker, 1)
        worker.stop(cancel_pending=True)

        self.assertEqual([task.task_id for task in canceled], [canceled_task.task_id])
        self.assertEqual(seen, ["keep-me"])
        self.assertEqual([result.task_id for result in results], [kept_task.task_id])


if __name__ == "__main__":
    unittest.main()
