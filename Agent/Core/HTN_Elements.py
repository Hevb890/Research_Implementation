class Capability:
    """The bridge between the Planner and the real-world functions."""
    def __init__(self, name, func, target_module):
        self.name = name
        self.func = func
        self.target_module = target_module

    def invoke(self, agent, context, **kwargs):
        return self.func(agent, context, **kwargs)

class Operator:
    """A primitive task that the planner can execute."""
    def __init__(self, task_id, capability, params=None):
        self.task_id = task_id
        self.capability = capability
        self.params = params or {}

class Method:
    """A compound task that breaks down into subtasks."""
    def __init__(self, name, target_task, subtasks, constraint_fn, sop, score_fn=None):
        self.name = name
        self.target_task = target_task
        self.subtasks = subtasks 
        self.constraint_fn = constraint_fn 
        self.sop = sop
        self.score_fn = score_fn

    def score(self, lkb) -> float:
        """
        Evaluate this method's fitness against the current LKB.
        Wraps score_fn in a try/except so a buggy score_fn
        degrades gracefully to 0.0 instead of crashing the planner.
        """
        try:
            return float(self.score_fn(lkb))
        except Exception:
            return 0.0
        
    def is_applicable(self, lkb) -> bool:
        """
        Hard gate: can this method be used at all?
        Wraps constraint_fn for safety.
        """
        try:
            return bool(self.constraint_fn(lkb))
        except Exception:
            return False
        
    



