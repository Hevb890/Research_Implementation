import queue
import threading
# from google import genai
# from google.genai import types

class Capability:
    """The bridge between the Planner and the real-world functions."""
    def __init__(self, name, func, module_target):
        self.name = name
        self.func = func
        self.module_target = module_target

    def invoke(self, agent, context, **kwargs):
        # print(f"[{self.module_target}] Executing {self.name}...")
        return self.func(agent, context, **kwargs)

class Operator:
    """A primitive task that the planner can execute."""
    def __init__(self, task_id, capability, params=None):
        self.task_id = task_id
        self.capability = capability
        self.params = params or {}

class Method:
    """A compound task that breaks down into subtasks."""
    def __init__(self, name, target_task, subtasks, constraint_fn):
        self.name = name
        self.target_task = target_task
        self.subtasks = subtasks # List of task_id strings
        self.constraint_fn = constraint_fn # Executable logic

# Dummy Observer Module
class Observer:
    def __init__(self, agent_id, triggering_module):
        self.agent_id = agent_id
        self.triggering_module = triggering_module
        self.subscriptions = {}
    
    def on_update_recieved(self, var_name, new_value):
        if var_name in self.subscriptions:
            task_id, priority = self.subscriptions[var_name]
            if self._evaluate_condition(var_name, new_value):
                print("Checking the significance of Observed Change")
                self.triggering_module.activate(task_id, priority)

    def _evaluate_condition(self, var_name, value):
        if isinstance(value, bool):
            return value
        return value is not None

# Triggering Module
class TriggeringModule:
    def __init__(self, htn_planner):
        self.htn_planner = htn_planner
        self._task_queue = queue.PriorityQueue()
        self._start_engine()

    def _activate(self, task_id, priority=10):
        self._task_queue.put((priority, task_id))

    def _start_engine(self):
        def process():
            while True:
                priority, task_id = self._task_queue.get()
                self.htn_planner.plan(task_id)
                self._task_queue.task_done()
        threading.Thread(target=process, daemon=True).start()

# Communication Module using LLM
# class CommunicationModule:
#     def __init__(self, api_key, model_name):
#         """
#             Modern LLM Communication Module using the google-genai SDK.
#             Handles multi-agent message dispatching and state-aware generation.
#         """
#         self.client = genai.Client(api_key=api_key)
#         self.model_name = model_name
#         self.model_id = model_name
#         self.channels = {}
    
#     def generate_agent_message(self, target_id, lkb_context):
#         """
#             Acts as the 'Node' in the communication flow.
#             Translates LKB facts into a targeted message for a specific agent.
#         """
#         if target_id not in self.channels:
#             self.channels[target_id] = []
        



#     def generate_message(self, context_data):
#         prompt = f"As an autonomous agent, communicate the following status {context_data}"
#         response = "Sample Response"
#         return response
    
#     def send_external(self, agent_id, message):
#         """Logic of communicating to other agents"""
#         return True


