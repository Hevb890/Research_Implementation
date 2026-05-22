class TaskConstraint:
    """
    A named feasibility predicate attached to a specific task_id.
 
    Parameters
    ----------
    name       : str  – human-readable label shown in trace logs
    predicate  : callable(lkb) -> bool
                 Pure read of LKB. Must NOT modify state.
                 Return True  = this task CAN proceed
                 Return False = this task CANNOT proceed
 
    Usage
    -----
    Stock check for PICK_ITEM:
        TaskConstraint(
            name      = "stock_available",
            predicate = lambda lkb: lkb.get_param("stock_level") > 0
        )
 
    Payment gateway reachable before CHARGE_BUYER:
        TaskConstraint(
            name      = "payment_gateway_online",
            predicate = lambda lkb: lkb.get_param("gateway_status") == "UP"
        )
    """

    def __init__(self, name:str, predicate):
        self.name = name
        self.predicate = predicate

    def check(self, lkb) -> bool:
        """Evaluate predicate safely; failure -> False (conservative)"""
        try:
            return bool(self.predicate(lkb))
        except Exception:
            return False
        
    def __repr__(self):
        return f"TaskConstraint(name={self.name!r})"


class ConstraintPropogator:
    """
    Holds the constraint registry and runs the propagation pass.
 
    The registry maps:
        task_id (str) -> [TaskConstraint, ...]
 
    Usage
    -----
    Build once per domain, pass into HTNSolver:
 
        propagator = ConstraintPropagator()
        propagator.register("PICK_ITEM",    [stock_ok, warehouse_open])
        propagator.register("CHARGE_BUYER", [gateway_ok, balance_ok])
 
        solver = HTNSolver(..., propagator=propagator)
 
    Design rules
    ------------
    • Propagation is CHEAP: pure LKB reads, no I/O, no Gemini calls.
    • It runs BEFORE any operator executes, catching dead-end
      decompositions early.
    • Tasks with no registered constraints always pass (feasible=True).
    • A single violation aborts the whole subtask list immediately
      (fail-fast: no point checking further if one step is broken).
    """

    def __init__(self):
        self.registry: dict[str, list[TaskConstraint]] = {}

    def register(self, task_id: str, constraints: list):
        """
        Attach a list of TaskConstraints to a task_id.
        Can be called multiple times; constraints accumulate.
        """
        if task_id not in self._registry:
            self._registry[task_id] = []
        self._registry[task_id].extend(constraints)
 
    def propagate(self, subtasks: list, lkb) -> tuple:
        """
        Run all registered constraints for every task in `subtasks`.
 
        Parameters
        ----------
        subtasks : list[str]   – the subtask_id list from a Method
        lkb      : LocalKnowledgeBase
 
        Returns
        -------
        (feasible: bool, violations: list[dict])
 
        violations is a list of dicts:
            { "task": task_id, "constraint": constraint_name }
        so the solver can log EXACTLY what failed and why.
 
        Algorithm
        ---------
        For each subtask in order:
            For each TaskConstraint registered for that subtask:
                Call constraint.check(lkb)
                If False → record violation, return immediately (fail-fast)
        If all pass → return (True, [])
        """
        for task_id in subtasks:
            constraints = self._registry.get(task_id, [])
            for tc in constraints:
                if not tc.check(lkb):
                    violation = {
                        "task":       task_id,
                        "constraint": tc.name
                    }
                    return False, [violation]   
 
        return True, []   
 
    def get_registered_tasks(self) -> list:
        """Return list of task_ids that have constraints registered."""
        return list(self._registry.keys())
 
    def __repr__(self):
        counts = {k: len(v) for k, v in self._registry.items()}
        return f"ConstraintPropagator(registry={counts})"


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
        
    def __repr__(self):
        return f"Method(name={self.name!r}, target={self.target_task!r})"
        
    



