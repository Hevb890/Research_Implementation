class Capability:
    """The bridge between the Planner and the real-world functions."""
    def __init__(self, name, func, target_module):
        self.name = name
        self.func = func
        self.target_module = target_module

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



