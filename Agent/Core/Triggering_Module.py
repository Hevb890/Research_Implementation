import queue
import threading

class TriggeringModule:
    def __init__(self, htn_planner, agent):
        self.planner = htn_planner
        self.agent = agent
        self._task_queue = queue.PriorityQueue()
        threading.Thread(target=self._worker, daemon=True).start()

    def _activate(self, task_id, priority=10):
        self._task_queue.put((priority, task_id))

    def _worker(self):
        while True:
            priority, task_id = self._task_queue.get()
            plan = self.planner.plan([task_id])
            if plan:
                self.agent.execute_plan(plan)
            self._task_queue.task_done()