from threading import Event
import unittest

from src.app import BackgroundTaskManager


class BackgroundTaskTests(unittest.TestCase):
    def test_finished_history_is_bounded_without_evicting_a_running_job(self):
        manager = BackgroundTaskManager(max_workers=2)
        release = Event()
        entered = Event()
        self.addCleanup(manager.executor.shutdown)
        self.addCleanup(release.set)

        def wait_for_release():
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test did not release the active job")
            return "saved"

        running = manager.submit("batch", "进行中的任务", wait_for_release)
        self.assertTrue(entered.wait(5))
        completed = []
        for index in range(260):
            task = manager.submit("index", "更新索引", lambda: index)
            completed.append(task["id"])
            self.assertEqual(manager.wait(task["id"])["result"], index)

        self.assertEqual(manager.get(running["id"])["status"], "running")
        self.assertIsNone(manager.get(completed[0]))
        self.assertIsNone(manager.get(completed[1]))
        self.assertEqual([task["id"] for task in manager.list(limit=2)],
                         completed[-2:][::-1])
        release.set()
        self.assertEqual(manager.wait(running["id"])["result"], "saved")

    def test_recent_failure_stays_available_to_the_caller(self):
        manager = BackgroundTaskManager()
        self.addCleanup(manager.executor.shutdown)

        def unavailable():
            raise RuntimeError("模型服务暂不可用")

        task_id = manager.submit("batch", "生成建议", unavailable)["id"]
        task = manager.wait(task_id)
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["error"], "模型服务暂不可用")
