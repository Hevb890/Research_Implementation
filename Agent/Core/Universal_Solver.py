# ============================================================
# Universal_Solver.py  —  Recursive async HTN planner
#
# FIVE features now active:
#   ① DMS  ② CP  ③ Preconditions+Effects  ④ Reactive Replanning
#   ⑤ AUTONOMOUS CONSTRAINT LEARNING  ← NEW
#
#   HTNSolver gains an optional `learner` (ConstraintLearner).
#   Two recording sites in _decompose_compound:
#     [B1] constraint_fn() FAIL  → learner.record_failure(method.target_task, ...)
#     [B2] propagate()     FAIL  → learner.record_failure(violated subtask, ...)
#   TriggeringModule._execute_plan handles the third site (precondition failures).
#
# THREE features previously active:
#
# ① DYNAMIC METHOD SELECTION
#    _rank_methods() sorts by score_fn before constraint loop.
#
# ② CONSTRAINT PROPAGATION
#    _propagate_before_recurse() prunes dead-end methods before
#    any recursion using ConstraintPropagator.
#
# ③ OPERATOR PRECONDITIONS + EFFECTS  ← NEW this session
#    _execute_operator() replaces the raw [op] list return.
#    It wraps invoke() in three steps:
#
#      STEP 1 — PRECONDITION CHECK
#        op.check_preconditions(lkb)
#        If any precondition fails: raise PreconditionViolation.
#        The solver catches this, logs it, and returns None
#        so the caller can trigger replanning.
#        This is the runtime complement to ② (propagation).
#
#      STEP 2 — INVOKE
#        op.capability.invoke(agent_ref, context)
#        The actual API call / computation.
#
#      STEP 3 — EFFECT APPLICATION
#        op.apply_effects(lkb, result)
#        Writes the operator's output into LKB immediately.
#        Downstream operators in the same plan now see fresh state.
#        This closes Gap 1 (operators never executed) and
#        Gap 3 (stale LKB) from the original framework analysis.
#
#    The complete decision timeline is now:
#
#      PLANNING PHASE (pure LKB reads, no API calls)
#      ────────────────────────────────────────────
#      [A] Rank methods by score_fn                ← ①
#      [B] For each ranked method:
#           [B1] constraint_fn()                   ← original
#           [B2] ConstraintPropagator.propagate()  ← ②
#           [B3] Recurse into subtasks
#           [B4] Backtrack on failure
#
#      EXECUTION PHASE (actual API calls + LKB writes)
#      ───────────────────────────────────────────────
#      [C] For each Operator in plan:
#           [C1] check_preconditions(lkb)          ← ③
#                Fail → PreconditionViolation → caller replans
#           [C2] invoke()                          ← original
#           [C3] apply_effects(lkb, result)        ← ③
#                LKB updated → next operator sees fresh state
# ============================================================

from Agent.Core.Trace_Logger import global_trace
from Agent.Core.HTN_Elements import PreconditionViolation, EffectApplicationError


class HTNSolver:

    def __init__(
        self,
        domain_methods,
        operator_registry,
        lkb,
        agent_id,
        agent_ref,
        propagator=None,       # ② optional ConstraintPropagator
        learner=None           # ⑤ optional ConstraintLearner
    ):
        self.methods    = domain_methods
        self.operators  = operator_registry
        self.lkb        = lkb
        self.agent_id   = agent_id
        self.agent_ref  = agent_ref
        self.propagator = propagator
        self.learner    = learner   # ⑤

    # ──────────────────────────────────────────────────────────
    # PUBLIC ENTRY POINT
    # ──────────────────────────────────────────────────────────

    async def plan(self, tasks, parent_node_id=None):
        """
        Unified planning process: decomposition + execution + communication.

        Planning in this framework is a single recursive process:
          - Compound task  → select method (DMS+CP) → recurse into subtasks
          - Primitive task → execute inline (precondition → invoke → effects)
          - REQUEST/TALK   → communicate inline (speak() → remote runs → LKB synced)

        Each step updates the LKB immediately. The next decision is made
        against the current world state — not the state at planning start.
        This is online planning: decompose, act, observe, continue.

        Returns True on success, False/None on failure.
        Backtracking still works: if a method's subtasks fail, the solver
        tries the next ranked method with the current LKB state.
        """
        if not tasks:
            return True   # all tasks completed

        current_task    = tasks[0]
        remaining_tasks = tasks[1:]

        global_trace.add_log(self.agent_id, f"Processing task → {current_task}")

        is_primitive = current_task in self.operators
        is_compound  = current_task in self.methods

        if not is_primitive and not is_compound:
            global_trace.add_log(
                self.agent_id,
                f"CRITICAL FAILURE: '{current_task}' not in Methods or Operators."
            )
            return None

        current_node_id = global_trace.add_node(
            label    = current_task,
            agent_id = self.agent_id,
            node_type= "Primitive" if is_primitive else "Compound"
        )
        if parent_node_id:
            try:
                global_trace.add_edge(parent_node_id, current_node_id, label="Workflow Link")
            except Exception as e:
                global_trace.add_log("SYSTEM", f"GRAPH ERROR: {e}")

        if is_compound:
            success = await self._decompose_compound(
                current_task, remaining_tasks, current_node_id, parent_node_id
            )
            if success:
                return True

        if is_primitive:
            return await self._resolve_primitive(
                current_task, remaining_tasks, current_node_id, parent_node_id
            )

        return False

    # ──────────────────────────────────────────────────────────
    # ① DYNAMIC METHOD SELECTION
    # ──────────────────────────────────────────────────────────

    def _rank_methods(self, task_id: str) -> list:
        candidates = self.methods.get(task_id, [])
        if not candidates:
            return []

        scored = [(method.score(self.lkb), method) for method in candidates]
        scored.sort(key=lambda pair: pair[0], reverse=True)

        ranking_summary = "  |  ".join(f"{m.name}={s:.3f}" for s, m in scored)
        global_trace.add_log(
            self.agent_id,
            f"[DMS] Ranked methods for '{task_id}': {ranking_summary}"
        )
        return [method for _, method in scored]

    # ──────────────────────────────────────────────────────────
    # ② CONSTRAINT PROPAGATION
    # ──────────────────────────────────────────────────────────

    def _propagate_before_recurse(self, method) -> tuple:
        if self.propagator is None:
            return True, ""

        feasible, violations = self.propagator.propagate(method.subtasks, self.lkb)
        if not feasible:
            v = violations[0]
            reason = f"subtask '{v['task']}' violates constraint '{v['constraint']}'"
            return False, reason
        return True, ""

    # ──────────────────────────────────────────────────────────
    # COMPOUND TASK DECOMPOSITION  (① + ②)
    # ──────────────────────────────────────────────────────────

    async def _decompose_compound(
        self, task_id, remaining_tasks, current_node_id, parent_node_id
    ):
        global_trace.add_log(
            self.agent_id,
            f"Compound task '{task_id}' — selecting decomposition method"
        )

        ranked_methods = self._rank_methods(task_id)

        for method in ranked_methods:

            # [B1] Binary gate
            if not method.is_applicable(self.lkb):
                global_trace.add_log(
                    self.agent_id,
                    f"[DMS] Method '{method.name}' skipped — constraint_fn FAILED"
                )
                # ⑤ Record: method-level constraint_fn failure
                if self.learner:
                    self.learner.record_failure(
                        task_id         = method.target_task,
                        constraint_name = f"constraint_fn:{method.name}",
                        lkb_at_failure  = self.lkb
                    )
                continue

            # [B2] Propagation pre-flight
            feasible, reason = self._propagate_before_recurse(method)
            if not feasible:
                global_trace.add_log(
                    self.agent_id,
                    f"[CP]  Method '{method.name}' pruned — {reason} "
                    f"(saved recursion into {len(method.subtasks)} subtasks)"
                )
                # ⑤ Record: propagation-level constraint failure
                if self.learner and self.propagator:
                    _, violations = self.propagator.propagate(method.subtasks, self.lkb)
                    for v in violations:
                        self.learner.record_failure(
                            task_id         = v["task"],
                            constraint_name = v["constraint"],
                            lkb_at_failure  = self.lkb
                        )
                continue

            # [B3] Recurse
            score = method.score(self.lkb)
            global_trace.add_log(
                self.agent_id,
                f"[DMS] Applying method '{method.name}' "
                f"(score={score:.3f})  [CP] subtasks pre-validated ✓"
            )

            if parent_node_id:
                try:
                    global_trace.add_edge(
                        parent_node_id, current_node_id, label=method.name
                    )
                except Exception as e:
                    global_trace.add_log("SYSTEM", f"GRAPH ERROR: {e}")

            sub_plan = await self.plan(method.subtasks, parent_node_id=current_node_id)
            if sub_plan is not None:
                remaining_plan = await self.plan(
                    remaining_tasks, parent_node_id=parent_node_id
                )
                if remaining_plan is not None:
                    return True

            # [B4] Backtrack
            global_trace.add_log(
                self.agent_id,
                f"[DMS] Method '{method.name}' subtask planning failed — backtracking"
            )

        global_trace.add_log(
            self.agent_id,
            f"[DMS][CP] No viable method found for '{task_id}'"
        )
        return False

    # ──────────────────────────────────────────────────────────
    # ③ NEW: OPERATOR EXECUTION  — preconditions + effects
    # ──────────────────────────────────────────────────────────

    async def _execute_operator(self, op, context: dict = None) -> dict:
        """
        Execute a single Operator through the full ③ lifecycle:

        STEP 1 — PRECONDITION CHECK
            Reads current LKB. Raises PreconditionViolation if any
            precondition fails. The caller (_resolve_primitive) catches
            this and returns None, which propagates as a plan failure
            that the TriggeringModule can use to trigger replanning.

        STEP 2 — INVOKE
            Calls op.capability.invoke(agent_ref, context).
            This is where the actual API call or computation happens.

        STEP 3 — EFFECT APPLICATION
            op.apply_effects(lkb, result) writes the output into LKB
            immediately so downstream operators see fresh state.
            Failed effects are logged but do not abort the plan.

        Returns
        -------
        dict with keys:
            "result"          : raw return value from invoke()
            "effects_applied" : list of effect names that succeeded
            "effects_failed"  : list of effect names that failed
        """
        context = context or {}

        # ── STEP 1: Precondition check ─────────────────────────
        ok, failed_pre = op.check_preconditions(self.lkb)
        if not ok:
            global_trace.add_log(
                self.agent_id,
                f"[OP③] Operator '{op.task_id}' BLOCKED — "
                f"precondition '{failed_pre}' FAILED at execution time"
            )
            raise PreconditionViolation(op.task_id, failed_pre)

        pre_count = len(op.preconditions)
        if pre_count > 0:
            global_trace.add_log(
                self.agent_id,
                f"[OP③] Operator '{op.task_id}' — "
                f"{pre_count} precondition(s) PASSED ✓"
            )

        # ── STEP 2: Invoke ─────────────────────────────────────
        global_trace.add_log(
            self.agent_id,
            f"[OP③] Invoking '{op.task_id}'"
        )
        result = op.capability.invoke(self.agent_ref, context)

        # Handle awaitables (async capability functions)
        if hasattr(result, "__await__"):
            result = await result

        global_trace.add_log(
            self.agent_id,
            f"[OP③] '{op.task_id}' invoked successfully"
        )

        # ── STEP 3: Effect application ─────────────────────────
        effects_failed = op.apply_effects(self.lkb, result)

        applied_names = [e.name for e in op.effects if e.name not in effects_failed]
        if applied_names:
            global_trace.add_log(
                self.agent_id,
                f"[OP③] Effects applied to LKB: {applied_names}"
            )
        if effects_failed:
            global_trace.add_log(
                self.agent_id,
                f"[OP③] WARNING — effects FAILED (LKB may be stale): {effects_failed}"
            )

        return {
            "result":          result,
            "effects_applied": applied_names,
            "effects_failed":  effects_failed,
        }

    # ──────────────────────────────────────────────────────────
    # PRIMITIVE TASK RESOLUTION  (updated to use _execute_operator)
    # ──────────────────────────────────────────────────────────

    async def _resolve_primitive(
        self, task_id, remaining_tasks, current_node_id, parent_node_id
    ):
        """
        Resolve a primitive task.

        TALK/REQUEST operators still trigger cross-agent negotiation
        (unchanged). All other operators now go through
        _execute_operator() which enforces the ③ lifecycle.

        If a PreconditionViolation is raised during execution
        the operator is treated as a plan failure — None is returned
        so the solver backtracks and the TriggeringModule can replan.
        """
        op = self.operators[task_id]

        # ── Cross-agent communication ──────────────────────────
        # REQUEST/TALK operators call speak() HERE during planning.
        # This IS the planning action for inter-agent coordination —
        # the solver needs the response (EXECUTE/COUNTER/REJECT) to
        # decide whether to continue planning or backtrack.
        # The response also syncs the remote agent's LKB state back,
        # making those values available to remaining subtasks.
        if 'REQUEST' in op.task_id or 'TALK' in op.task_id:
            target_agent = op.params.get("target_agent", "BROADCAST")
            intent       = op.params.get("intent", task_id)

            global_trace.add_log(
                self.agent_id,
                f"Initiating negotiation with {target_agent} for '{intent}'"
            )

            negotiation_result = await self.agent_ref.speak(
                recipient_id   = target_agent,
                need           = intent,
                performative   = "CFP",
                parent_trace_id= current_node_id
            )

            if (isinstance(negotiation_result, dict)
                    and negotiation_result.get("status") == "COMPLETED"):
                returned_data = negotiation_result.get("returned_data", {})
                for key, val in returned_data.items():
                    self.lkb.update_param(key, val)
                global_trace.add_log(
                    self.agent_id,
                    f"Delegation to {target_agent} succeeded. LKB synced."
                )
                bridge_node_id = global_trace.add_node(
                    f"Success: {intent}", target_agent, "COMMUNICATION"
                )
                global_trace.add_edge(
                    current_node_id, bridge_node_id, label="Synced Result"
                )
            elif (isinstance(negotiation_result, dict)
                  and negotiation_result.get("status") == "IN_PROGRESS"):
                global_trace.add_log(
                    self.agent_id, "Negotiation in progress."
                )
            else:
                global_trace.add_log(
                    self.agent_id, "Negotiation rejected. Backtracking."
                )
                return None

        # ── Execute operator inline ───────────────────────────
        # Precondition check → invoke → apply effects → LKB updated
        ok, failed_pre = op.check_preconditions(self.lkb)
        if not ok:
            global_trace.add_log(
                self.agent_id,
                f"Precondition '{failed_pre}' failed for '{op.task_id}' — backtracking"
            )
            self.lkb.update_param(f"{op.task_id}_failed", failed_pre)
            return False

        try:
            if hasattr(self.lkb, 'state'):
                lkb_dict = dict(self.lkb.state)
            elif hasattr(self.lkb, 'get_all'):
                lkb_dict = self.lkb.get_all()
            else:
                lkb_dict = {}

            context = {**op.params, **lkb_dict}
            result  = op.capability.invoke(self.agent_ref, context)
            if hasattr(result, "__await__"):
                result = await result

            failed_fx = op.apply_effects(self.lkb, result)
            applied   = [e.name for e in op.effects if e.name not in failed_fx]
            if applied:
                global_trace.add_log(
                    self.agent_id,
                    f"'{op.task_id}' executed. Effects → LKB: {applied}"
                )
            else:
                global_trace.add_log(
                    self.agent_id, f"'{op.task_id}' executed."
                )
        except Exception as e:
            global_trace.add_log(
                self.agent_id, f"'{op.task_id}' raised error: {e}"
            )
            self.lkb.update_param(f"{op.task_id}_error", str(e))
            return False

        # Wire graph
        if parent_node_id:
            global_trace.add_edge(parent_node_id, current_node_id, label="Atomic Step")

        # Continue with remaining tasks — LKB now reflects this operator's effects
        return await self.plan(remaining_tasks, parent_node_id=parent_node_id)