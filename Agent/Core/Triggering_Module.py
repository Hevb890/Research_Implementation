import queue
import threading

class TriggeringModule:
    def __init__(self, htn_planner, agent):
        self.planner = htn_planner
        self.agent = agent
        self._task_queue = queue.PriorityQueue()
        self.current_task = None
        threading.Thread(target=self._worker, daemon=True).start()

    def _activate(self, task_id, priority=10, origin_node=None):
        self._task_queue.put((priority, task_id, origin_node))

    def _worker(self):
        while True:
            priority, task_id, origin_node = self._task_queue.get()
            self.current_task = task_id
            plan = self.planner.plan([task_id])
            if plan:
                self.agent.execute_plan(plan, origin_node=origin_node)
            self.current_task = None
            self._task_queue.task_done()