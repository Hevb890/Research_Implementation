import queue
import threading
from Agent.Core.Trace_Logger import global_trace

class TriggeringModule:
    def __init__(self, htn_planner, agent):
        self.planner = htn_planner
        self.agent = agent
        self._task_queue = queue.PriorityQueue()
        self.active_tasks = set() # Track what is currently queued/running
        self.lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    def _activate(self, task_id, priority=10, origin_node=None):
        with self.lock:
            # Prevent the same task from being spammed if it's already in progress
            if task_id in self.active_tasks:
                return
            self.active_tasks.add(task_id)
            self._task_queue.put((priority, task_id, origin_node))
            global_trace.add_log(self.agent.ID, f"Task {task_id} queued with priority {priority}.")

    def _worker(self):
        while True:
            priority, task_id, origin_node = self._task_queue.get()
            try:
                global_trace.add_log(self.agent.ID, f"Starting decomposition for: {task_id}.")
                plan = self.planner.plan([task_id])
                if plan:
                    global_trace.add_log(self.agent.ID, f"Generated plan for {task_id}.")
                else:
                    global_trace.add_log(self.agent.ID, f"Failed to generate plan for {task_id}.")
            except Exception as e:
                global_trace.add_log("System", f"Error in TriggerWorker: {str(e)}.")
            finally:
                with self.lock:
                    if task_id in self.active_tasks:
                        self.active_tasks.remove(task_id)
                self._task_queue.task_done()