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
    def __init__(self, name:str, predicate):
        self.name = name
        self.predicate = predicate

    def check(self, lkb) -> bool:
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
        return list(self._registry.keys())
 
    def __repr__(self):
        counts = {k: len(v) for k, v in self._registry.items()}
        return f"ConstraintPropagator(registry={counts})"


class Capability:
    def __init__(self, name, func, target_module):
        self.name = name
        self.func = func
        self.target_module = target_module

    def invoke(self, agent, context, **kwargs):
        return self.func(agent, context, **kwargs)

class Operator:
    def __init__(self, task_id, capability, params=None, preconditions=None, effects=None, tool_schema=None):
        self.task_id = task_id
        self.capability = capability
        self.params = params or {}
        self.preconditions = preconditions or []
        self.effects = effects or []
        self.tool_schema = tool_schema or self._auto_schema(task_id, params or {})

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
    KEY_PREFIX = "acl:failure"

    def __init__(self, lkb, agent_id: str, max_snapshots: int = 50):
        self.lkb = lkb
        self.agent_id = agent_id
        self.max_snapshots = max_snapshots

    def record_failure(self, task_id: str, constraint_name: str, lkb_at_failure) -> None:
        snapshot = self._snapshot(lkb_at_failure)
        key = self._key(task_id, constraint_name)

        history = self._load(key)
        history.append(snapshot)

        if len(history) > self.max_snapshots:
            history = history[-self.max_snapshots:]

        self._save(key, history)

    def get_failure_patterns(self, task_id: str, constraint_name: str) -> dict:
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
                           
                            learned_name = f"learned_{task_id}_{var}_not_{val}"
                            blocking_val = val   
 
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
    



