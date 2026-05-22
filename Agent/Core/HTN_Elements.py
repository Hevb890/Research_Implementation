class PreCondition:
    """
    A named predicate checked immediately before an Operator
    calls invoke(). Reads live LKB state at execution time.
 
    Parameters
    ----------
    name      : str  – shown in trace logs and error messages
    predicate : callable(lkb) -> bool
                Pure read. Must NOT modify state.
 
    Design note
    -----------
    Preconditions differ from TaskConstraints (feature ②):
      TaskConstraint — structural check BEFORE recursion
                       "will this task be reachable at all?"
      Precondition   — runtime check AT EXECUTION TIME
                       "is the world still correct RIGHT NOW?"
 
    Example: FETCH_PRODUCT precondition
        Precondition(
            name      = "product_id_known",
            predicate = lambda lkb: lkb.get_param("product_id") is not None
        )
    """
    def __init__(self, name:str, predicate):
        self.name = name
        self.predicate = predicate

    def check(self, lkb) -> bool:
        try:
            return bool(self.predicate(lkb))
        except Exception:
            return False
        
    def __repr__(self):
        return f"Precondition(name={self.name!r})"

class Effect:
    """
    A named state transition applied to the LKB immediately
    after an Operator's invoke() returns successfully.
 
    Parameters
    ----------
    name      : str  - shown in trace logs
    apply     : callable(lkb, result) -> None
                Writes the operator's output into LKB.
                `result` is whatever invoke() returned.
                Must NOT raise — wrap in try/except internally.
 
    Why result is passed to apply()
    --------------------------------
    The operator's return value (e.g. fetched price, stock count,
    FX rate) is the data that needs to land in LKB so downstream
    operators can read it. Passing result to apply() means effects
    don't have to re-read from an external source — they just
    extract what the operator already returned.
 
    Example: after FETCH_PRODUCT writes product price to LKB
        Effect(
            name  = "store_fetched_price",
            apply = lambda lkb, result: lkb.update_param(
                "fetched_price", result.get("price", 0)
            )
        )
    """
    def __init__(self, name:str, apply):
        self.name = name
        self.apply = apply

    def apply(self, lkb, result=None) -> None:
        try:
            self.apply(lkb, result)
        except Exception as e:
            raise EffectApplicationError(self.name, e)
    
    def __repr__(self):
        return f"Effect(name={self.name!r})"

class EffectApplicationError(Exception):
    """Raised when an Effect's apply() function fails."""
    def __init__(self, effect_name: str, cause: Exception):
        self.effect_name = effect_name
        self.cause       = cause
        super().__init__(f"Effect '{effect_name}' failed: {cause}")
 
 
class PreconditionViolation(Exception):
    """Raised when a Precondition check fails at execution time."""
    def __init__(self, op_task_id: str, precondition_name: str):
        self.op_task_id        = op_task_id
        self.precondition_name = precondition_name
        super().__init__(
            f"Operator '{op_task_id}' precondition '{precondition_name}' failed"
        )

class TaskConstraint:
    """
    A named feasibility predicate attached to a specific task_id.
 
    Parameters
    ----------
    name       : str  - human-readable label shown in trace logs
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


class ConstraintPropagator:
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

    def _register(self, task_id: str, constraints: list):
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
    def __init__(self, task_id, capability, params=None, preconditions=None, effects=None):
        self.task_id = task_id
        self.capability = capability
        self.params = params or {}
        self.preconditions = preconditions or {}
        self.effects = effects or {}

    def check_preconditions(self, lkb) -> tuple:
        """
        Verify all preconditions against current LKB.
 
        Returns
        -------
        (ok: bool, failed_name: str | None)
 
        Called by the executor immediately before invoke().
        """
        for pre in self.preconditions:
            if not pre.check(lkb):
                return False, pre.name
        return True, None
 
    def apply_effects(self, lkb, result=None) -> list:
        """
        Write all declared effects into LKB after invoke() succeeds.
 
        Parameters
        ----------
        lkb    : LocalKnowledgeBase
        result : whatever invoke() returned (passed to each Effect)
 
        Returns
        -------
        list of effect names that FAILED (empty = all succeeded)
 
        Errors are collected rather than raised so partial effects
        still land in LKB — the caller decides whether to continue.
        """
        failed = []
        for effect in self.effects:
            try:
                effect.apply(lkb, result)
            except EffectApplicationError as e:
                failed.append(e.effect_name)
        return failed
 
    def simulate_effects(self, lkb) -> None:
        """
        Apply effects with result=None for forward-chain simulation.
 
        Used when the planner wants to reason about what state the
        world will be in AFTER this operator, without actually
        calling the capability's external function.
 
        Effects that depend on a real result will gracefully no-op
        if they safely handle result=None.
        """
        self.apply_effects(lkb, result=None)
 
    def __repr__(self):
        return (
            f"Operator(task_id={self.task_id!r}, "
            f"preconditions={len(self.preconditions)}, "
            f"effects={len(self.effects)})"
        )

class Method:
    """A compound task that breaks down into subtasks."""
    def __init__(self, name, target_task, subtasks, constraint_fn, sop, score_fn=None):
        self.name = name
        self.target_task = target_task
        self.subtasks = subtasks 
        self.constraint_fn = constraint_fn 
        self.sop = sop
        self.score_fn = score_fn if score_fn is not None else (lambda lkb: 0.0)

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
        
class ConstraintLearner:
    """
    Records constraint failure history and derives new constraints
    from observed patterns.
 
    Parameters
    ----------
    lkb              : LocalKnowledgeBase
                       Failure history is stored here under "acl:" keys.
    agent_id         : str
                       Used for trace logging.
    max_snapshots    : int (default 50)
                       Cap per (task, constraint) pair to bound memory.
 
    Usage
    -----
    # Build once, pass to HTNSolver and TriggeringModule
    learner = ConstraintLearner(lkb, agent_id="BUYER_AGENT")
 
    # Recording (called automatically by solver + trigger):
    learner.record_failure("CHARGE_BUYER", "gateway_online", lkb)
 
    # Analysis:
    patterns = learner.get_failure_patterns("CHARGE_BUYER", "gateway_online")
    # → {"gateway_status": {"DOWN": 8, "TIMEOUT": 2}}
 
    # Prompt for Gemini:
    prompt = learner.build_gemini_prompt("CHARGE_BUYER", "gateway_online")
 
    # Auto-derived constraints ready to inject into propagator:
    new_constraints = learner.suggest_new_constraints("CHARGE_BUYER")
    for task_id, tc in new_constraints:
        propagator.register(task_id, [tc])

    """
        
    KEY_PREFIX = "acl:failure"

    def __init__(self, lkb, agent_id: str, max_snapshots: int = 50):
        self.lkb = lkb
        self.agent_id = agent_id
        self.max_snapshots = max_snapshots

    def record_failure(self, task_id: str, constraint_name: str, lkb_at_failure) -> None:
        """
        Record a constraint failure with the LKB snapshot that
        caused it.
 
        Snapshots are stored as flat dicts (string keys, primitive
        values) so they can be serialised and passed to Gemini.
        The list is capped at max_snapshots to prevent unbounded
        growth across long-running sessions.
 
        Parameters
        ----------
        task_id         : str  - which task/operator failed
        constraint_name : str  - which named constraint fired
        lkb_at_failure  : LKB - the LKB instance at the moment of failure
        """
        snapshot = self._snapshot(lkb_at_failure)
        key = self._key(task_id, constraint_name)

        history = self._load(key)
        history.append(snapshot)

        if len(history) > self.max_snapshots:
            history = history[-self.max_snapshots:]

        self._save(key, history)

    def get_failure_patterns(self, task_id: str, constraint_name: str) -> dict:
        """
        Analyse recorded snapshots for a specific (task, constraint)
        pair and return the value-frequency distribution of every
        LKB variable that appeared in those snapshots.
 
        Returns
        -------
        dict: { variable_name: { value: count, ... }, ... }
 
        Example output:
            {
              "gateway_status": {"DOWN": 8, "TIMEOUT": 2},
              "stock_level":    {0: 7, 1: 3}
            }
 
        A variable with one dominant value across many failures
        is a strong candidate for a new learned constraint:
            "gateway_status must not be DOWN before CHARGE_BUYER"
        """

        history = self._load(self._key(task_id, constraint_name))

        if not history:
            return {}
        
        patterns: dict = {}

        for snapshots in history:
            for var, val in snapshots.items():
                if var.startswith("acl:") or val is None:
                    continue
                hashable_val = str(val)
                if var not in patterns:
                    patterns[var] = {}
                patterns[var][hashable_val] = patterns[var].get(hashable_val,0) + 1
        return patterns
    
    def get_all_failure_counts(self) -> dict:
        """
        Return a summary of how many failures have been recorded
        per (task_id, constraint_name) pair.
 
        Returns
        -------
        dict: { "TASK_ID::CONSTRAINT": count, ... }
        """

        summary = {}
        try:
            if hasattr(self.lkb, '_params'):
                for key in self.lkb._params:
                    if key.startswith(self.KEY_PREFIX + ":"):
                        parts = key.split(":", 3)   # acl, failure, task, constraint
                        if len(parts) == 4:
                            label = f"{parts[2]}::{parts[3]}"
                            history = self._load(key)
                            summary[label] = len(history)
        except Exception:
            pass
        return summary
    
    def build_gemini_prompt(
        self,
        task_id:         str,
        constraint_name: str,
        max_examples:    int = 5
    ) -> str:
        """
        Build a prompt for Gemini that describes the failure history
        and asks for a tighter constraint suggestion.
 
        The caller passes this to CommunicationModule.generate_message()
        or directly to the Gemini API.
 
        Parameters
        ----------
        task_id         : str
        constraint_name : str
        max_examples    : int  - number of failure snapshots to include
 
        Returns
        -------
        str  - ready-to-send prompt
        """
        history  = self._load(self._key(task_id, constraint_name))
        patterns = self.get_failure_patterns(task_id, constraint_name)
 
        if not history:
            return (
                f"No failure history recorded for task='{task_id}' "
                f"constraint='{constraint_name}'."
            )
 
        examples = history[:max_examples]
        examples_str = "\n".join(
            f"  Example {i+1}: {snap}" for i, snap in enumerate(examples)
        )
        patterns_str = "\n".join(
            f"  {var}: {dist}" for var, dist in patterns.items()
        )
 
        return (
            f"You are an HTN planning constraint advisor.\n\n"
            f"The constraint '{constraint_name}' on task '{task_id}' "
            f"has failed {len(history)} time(s).\n\n"
            f"LKB STATE AT FAILURE (up to {max_examples} examples):\n"
            f"{examples_str}\n\n"
            f"VARIABLE FREQUENCY ANALYSIS:\n"
            f"{patterns_str}\n\n"
            f"Based on this failure history, suggest a tighter Python lambda "
            f"predicate of the form `lambda lkb: <condition>` that would have "
            f"correctly blocked these failures. "
            f"Return ONLY the lambda expression, nothing else."
        )
    
    def suggest_new_constraints(
        self,
        task_id:           str,
        min_failures:      int   = 3,
        dominance_threshold: float = 0.7
    ) -> list:
        """
        Derive new TaskConstraint objects from failure patterns
        without requiring Gemini — purely statistical.
 
        Algorithm
        ---------
        For each (task_id, constraint_name) pair with >= min_failures:
          For each variable in the failure snapshots:
            If one value accounts for >= dominance_threshold of
            all failures, create a TaskConstraint that blocks that
            (variable, value) combination.
 
        Parameters
        ----------
        task_id              : str
        min_failures         : int   - ignore patterns with fewer failures
        dominance_threshold  : float - 0.7 = one value in 70%+ of failures
 
        Returns
        -------
        list of (task_id, TaskConstraint) tuples, ready to register:
            for tid, tc in learner.suggest_new_constraints("CHARGE_BUYER"):
                propagator.register(tid, [tc])
        """
        suggestions = []
 
        try:
            if not hasattr(self.lkb, '_params'):
                return suggestions
 
            for key in list(self.lkb._params.keys()):
                if not key.startswith(f"{self.KEY_PREFIX}:{task_id}:"):
                    continue
 
                parts = key.split(":", 3)
                if len(parts) != 4:
                    continue
                constraint_name = parts[3]
 
                history = self._load(key)
                if len(history) < min_failures:
                    continue
 
                patterns = self.get_failure_patterns(task_id, constraint_name)
 
                for var, value_counts in patterns.items():
                    total = sum(value_counts.values())
                    for val, count in value_counts.items():
                        if count / total >= dominance_threshold:
                            # This value appears in >= threshold% of failures
                            # Create a constraint that blocks it
                            learned_name = f"learned_{task_id}_{var}_not_{val}"
                            blocking_val = val   # capture for closure
 
                            tc = TaskConstraint(
                                name      = learned_name,
                                predicate = lambda lkb, v=var, b=blocking_val: (
                                    str(lkb.get_param(v)) != b
                                )
                            )
                            suggestions.append((task_id, tc))
 
        except Exception:
            pass
 
        return suggestions

    def _key(self, task_id: str, constraint_name: str) -> str:
        return f"{self.KEY_PREFIX}:{task_id}:{constraint_name}"
 
    def _snapshot(self, lkb) -> dict:
        """Extract a flat, serialisable snapshot of LKB state."""
        try:
            if hasattr(lkb, '_params'):
                return {
                    k: v for k, v in lkb._params.items()
                    if not str(k).startswith("acl:")   
                }
            return {}
        except Exception:
            return {}
 
    def _load(self, key: str) -> list:
        try:
            val = self.lkb.get_param(key)
            return list(val) if isinstance(val, list) else []
        except Exception:
            return []
 
    def _save(self, key: str, history: list) -> None:
        try:
            self.lkb.update_param(key, history)
        except Exception:
            pass
 
    def __repr__(self):
        counts = self.get_all_failure_counts()
        return f"ConstraintLearner(pairs_tracked={len(counts)}, agent={self.agent_id})"
    



