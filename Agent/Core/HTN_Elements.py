from dataclasses import dataclass, field as _field

@dataclass
class AgentObjective:
    role: str
    goal_summary: str
    constraints: dict = _field(default_factory=dict)
    priorities: list = _field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "role":         self.role,
            "goal_summary": self.goal_summary,
            "constraints":  self.constraints,
            "priorities":   self.priorities,
        }

class PreCondition:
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
    def __init__(self, name:str, apply):
        self.name = name
        self._apply = apply

    def apply(self, lkb, result=None) -> None:
        try:
            self._apply(lkb, result)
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
   

    def __init__(self):
        self._registry = {}

    def _register(self, task_id: str, constraints: list):
        """
        Attach a list of TaskConstraints to a task_id.
        Can be called multiple times; constraints accumulate.
        """
        if task_id not in self._registry:
            self._registry[task_id] = []
        self._registry[task_id].extend(constraints)
 
    def propagate(self, subtasks: list, lkb) -> tuple:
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
    def __init__(self, task_id, capability, params=None, preconditions=None, effects=None, tool_schemas=None):
        self.task_id = task_id
        self.capability = capability
        self.params = params or {}
        self.preconditions = preconditions or []
        self.effects = effects or []
        self.tool_schemas = tool_schemas or self._auto_schema(task_id, params or {})

    def _auto_schema(self, task_id: str, params: dict) -> dict:
        def infer_type(value) -> str:
            if isinstance(value, bool):  return "boolean"
            if isinstance(value, int):   return "integer"
            if isinstance(value, float): return "number"
            if isinstance(value, list):  return "array"
            if isinstance(value, dict):  return "object"
            return "string"
 
        properties = {
            k: {"type": infer_type(v), "description": str(k)}
            for k, v in params.items()
        }
        return {
            "name":        task_id,
            "description": f"Execute {task_id}",
            "parameters": {
                "type":       "object",
                "properties": properties,
                "required":   [],
            },
        }
 

    def check_preconditions(self, lkb) -> tuple:
        for pre in self.preconditions:
            if not pre.check(lkb):
                return False, pre.name
        return True, None
 
    def apply_effects(self, lkb, result=None) -> list:
        failed = []
        for effect in self.effects:
            try:
                effect.apply(lkb, result)
            except EffectApplicationError as e:
                failed.append(e.effect_name)
        return failed
 
    def simulate_effects(self, lkb) -> None:
        self.apply_effects(lkb, result=None)
 
    def __repr__(self):
        return (
            f"Operator(task_id={self.task_id!r}, "
            f"preconditions={len(self.preconditions)}, "
            f"effects={len(self.effects)})"
        )

class Method:
    """A compound task that breaks down into subtasks."""
    def __init__(self, name, target_task, subtasks, constraint_fn, sop, score_fn=None, tool_schema=None):
        self.name = name
        self.target_task = target_task
        self.subtasks = subtasks 
        self.constraint_fn = constraint_fn 
        self.sop = sop
        self.score_fn = score_fn if score_fn is not None else (lambda lkb: 0.0)
        self.tool_schema = tool_schema or {
            "name":        target_task,
            "description": (
                f"Achieve goal: {target_task}. "
                f"Decomposes into: {', '.join(subtasks)}. "
                f"SOP: {sop}"
            ),
            "parameters": {
                "type":       "object",
                "properties": {},
                "required":   [],
            },
        }

    def score(self, lkb) -> float:
        try:
            return float(self.score_fn(lkb))
        except Exception:
            return 0.0
        
    def is_applicable(self, lkb) -> bool:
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
    



