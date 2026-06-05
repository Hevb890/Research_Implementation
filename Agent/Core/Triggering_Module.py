# ============================================================
# Triggering_Module.py
#
# FIVE features now active:
# ①DMS ②CP ③Pre+Effects ④Reactive ⑤ConstraintLearning
#
# ① DMS  ② CP  ③ Preconditions+Effects  ④ REACTIVE REPLANNING
#
# AUTONOMOUS TASK SELECTION (original domain design)
# ───────────────────────────────────────────────────
# evaluate_and_trigger() uses ChromaDB (agent.collection) to
# infer WHICH high-level task to run from the current context.
# This replaces the hard-coded task_id that the original
# _activate() required — the agent selects its own goal.
#
# HOW THE TWO PATHS RELATE
# ─────────────────────────
#
#   evaluate_and_trigger(context, origin_node)
#       ↓  ChromaDB RAG selects task_id
#   _activate(task_id, origin_node, replan_depth=0)
#       ↓  HTNSolver.plan() builds operator list (pure, no side effects)
#   _execute_plan(plan, ...)
#       ↓  Walks operators: precondition → invoke() → effects
#       ↓  On failure: writes "{op}_failed" to LKB → fires Observer
#   Observer.on_update_received("{op}_failed", ..., replan_depth=N+1)
#       ↓  Looks up recovery task_id from subscriptions
#   _activate(recovery_task_id, ..., replan_depth=N+1)
#       ↓  depth guard stops at max_replan_depth
#
# evaluate_and_trigger  = autonomous WHAT to do     (RAG selection)
# _activate             = autonomous HOW to do it   (HTN planning)
# _execute_plan         = doing it + feedback loop  (④ replanning)
#
# REPLAN DEPTH LIMIT
# ──────────────────
# max_replan_depth (default 3) prevents infinite failure loops.
# Only _activate is depth-guarded; evaluate_and_trigger always
# runs fresh (depth=0) because it is an external entry point.
# ============================================================

from Agent.Core.Trace_Logger import global_trace
from Agent.Core.HTN_Elements import PreconditionViolation


class TriggeringModule:

    def __init__(self, htn_planner, agent, max_replan_depth: int = 3):
        self.planner          = htn_planner
        self.agent            = agent
        self.active_tasks     = set()
        self.max_replan_depth = max_replan_depth
        # ⑤ ConstraintLearner — resolved from planner so there is one
        # shared instance across solver and trigger module
        self.learner = getattr(htn_planner, 'learner', None)

    # ──────────────────────────────────────────────────────────
    # AUTONOMOUS ENTRY POINT — RAG-based task selection
    # (original evaluate_and_trigger, now wired into ④ pipeline)
    # ──────────────────────────────────────────────────────────

    async def evaluate_and_trigger(self, context, origin_node):
        """
        Infer which high-level task to run from the current context
        using ChromaDB vector search (agent.collection), then hand
        off to _activate() which owns planning + execution + replanning.

        This is the EXTERNAL entry point called by the Observer.
        It always starts at replan_depth=0.

        Parameters
        ----------
        context     : any  – current LKB state / observation dict
        origin_node : str  – trace graph parent node id
        """
        global_trace.add_log(
            self.agent.ID,
            "Starting Inferencing to Identify a Suitable Task"
        )

        # ── ChromaDB RAG: select the best-matching task ────────
        search_results = self.agent.collection.query(
            query_texts=[str(context)],
            n_results=1
        )
        metadatas = search_results.get('metadatas', [[]])[0]

        if not metadatas:
            global_trace.add_log(
                self.agent.ID,
                "RAG search returned no results. Cannot select task."
            )
            return

        selected_task = metadatas[0].get('task_id')

        if not selected_task:
            global_trace.add_log(
                self.agent.ID,
                "RAG result had no task_id in metadata. Cannot select task."
            )
            return

        global_trace.add_log(
            self.agent.ID,
            f"RAG selected task: '{selected_task}'. Handing off to _activate."
        )

        # ── Hand off to _activate — owns planning + execution ──
        await self._activate(selected_task, origin_node, replan_depth=0)

    # ──────────────────────────────────────────────────────────
    # PLANNING + EXECUTION ENTRY POINT
    # Called by: evaluate_and_trigger (depth=0)
    #            Observer feedback loop (depth=N+1)
    # ──────────────────────────────────────────────────────────

    async def _activate(self, task_id: str, origin_node, replan_depth: int = 0):
        """
        Plan for task_id and execute the resulting operator list.

        Parameters
        ----------
        task_id      : str – task to plan for (selected by RAG or recovery)
        origin_node  : str – trace graph parent node id
        replan_depth : int – recursion depth guard (④)
        """

        # ── Depth guard ④ ──────────────────────────────────────
        if replan_depth > self.max_replan_depth:
            global_trace.add_log(
                self.agent.ID,
                f"[④] Max replan depth ({self.max_replan_depth}) reached "
                f"for '{task_id}'. Stopping."
            )
            return

        # ── Concurrency guard ──────────────────────────────────
        if task_id in self.active_tasks:
            global_trace.add_log(
                self.agent.ID,
                f"Task '{task_id}' already active. Skipping duplicate trigger."
            )
            return

        try:
            self.active_tasks.add(task_id)

            depth_label = f" [replan #{replan_depth}]" if replan_depth > 0 else ""
            global_trace.add_log(
                self.agent.ID,
                f"[④] Triggering plan for: '{task_id}'{depth_label}"
            )

            # ── ONLINE PLANNING + EXECUTION ─────────────────────
            # Humans do not plan everything then execute — they act,
            # observe the result, then decide what to do next.
            #
            # This loop implements that behaviour:
            #   1. Decompose the compound task into its subtasks (one method)
            #   2. For each subtask:
            #        a. If primitive → execute it immediately
            #           (effects write to LKB, world state updates)
            #        b. If compound  → recurse (plan + execute inline)
            #   3. After each execution the LKB reflects real world state
            #      so the NEXT decision is made against live data.
            #
            # Critical: REQUEST/TALK operators fire speak() here,
            # AFTER all prior primitive effects have written to LKB.
            # e.g. COMPUTE_OFFER writes offered_price before
            #      REQUEST_SELLER calls speak() — seller receives
            #      the live price, not a stale or missing value.
            await self._online_execute(task_id, origin_node, replan_depth)

        except Exception as e:
            global_trace.add_log("SYSTEM", f"Error in TriggeringModule._activate: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self.active_tasks.discard(task_id)

    # ──────────────────────────────────────────────────────────
    # ④ EXECUTE PLAN WITH FEEDBACK LOOP
    # ──────────────────────────────────────────────────────────

    async def _online_execute(
        self,
        task_id:      str,
        origin_node,
        replan_depth: int,
    ):
        """
        Online planning and execution — interleaved.

        For each subtask in the method decomposition:
          - If primitive: execute immediately, then continue
          - If compound:  recurse online (plan + execute that sub-goal)

        This mirrors how humans behave: act on the current situation,
        observe the result, then decide the next step with fresh
        information — never a complete upfront plan.

        The key consequence: REQUEST/TALK operators fire speak() only
        after all prior operators in the sequence have executed and
        written their effects to LKB. The receiver always gets live
        data, not stale values from before execution started.
        """
        # ── Step 1: decompose task → get subtasks from best method ──
        # Use the solver's DMS + propagation to select the best method
        # and get its subtask list — but do NOT recurse into subtasks yet.
        method = self._select_method(task_id)
        if method is None:
            # Primitive task — execute directly
            op = self.planner.operators.get(task_id)
            if op:
                await self._execute_single_operator(op, origin_node, replan_depth)
            else:
                global_trace.add_log(
                    self.agent.ID,
                    f"[online] '{task_id}' not found in methods or operators."
                )
            return

        global_trace.add_log(
            self.agent.ID,
            f"[online] Decomposed '{task_id}' → {method.subtasks} "
            f"via method '{method.name}' (score={method.score(self.planner.lkb):.2f})"
        )

        # ── Step 2: execute each subtask inline ─────────────────────
        for subtask_id in method.subtasks:
            if subtask_id in self.planner.methods:
                # Compound subtask — recurse online
                await self._online_execute(subtask_id, origin_node, replan_depth)
            elif subtask_id in self.planner.operators:
                # Primitive subtask — execute immediately
                op = self.planner.operators[subtask_id]
                success = await self._execute_single_operator(
                    op, origin_node, replan_depth
                )
                if not success:
                    # Operator failed — reactive replan fires via Observer
                    # Stop executing remaining subtasks in this method
                    return
            else:
                global_trace.add_log(
                    self.agent.ID,
                    f"[online] Subtask '{subtask_id}' not found — skipping."
                )

    def _select_method(self, task_id: str):
        """
        Use DMS scoring + constraint_fn to select the best applicable
        method for task_id against the current LKB state.
        Returns the Method object or None if task_id is primitive.
        """
        methods = self.planner.methods.get(task_id)
        if not methods:
            return None

        # Score and sort — same logic as Universal_Solver._rank_methods
        scored = sorted(
            [(m.score(self.planner.lkb), m) for m in methods],
            key=lambda x: x[0], reverse=True
        )

        # ② Propagation check before committing
        for score, method in scored:
            if not method.is_applicable(self.planner.lkb):
                continue
            if self.planner.propagator:
                feasible, violations = self.planner.propagator.propagate(
                    method.subtasks, self.planner.lkb
                )
                if not feasible:
                    v = violations[0]
                    global_trace.add_log(
                        self.agent.ID,
                        f"[online] Method '{method.name}' pruned — "
                        f"subtask '{v['task']}' violates '{v['constraint']}'"
                    )
                    continue
            global_trace.add_log(
                self.agent.ID,
                f"[online] Selected method '{method.name}' "
                f"(score={score:.2f}) for '{task_id}'"
            )
            return method

        return None

    async def _execute_single_operator(
        self, op, origin_node, replan_depth: int
    ) -> bool:
        """
        Execute one operator through the ③ lifecycle:
          precondition check → invoke → apply effects
        Returns True on success, False on failure.
        Failure fires the Observer feedback loop (④).
        """
        global_trace.add_log(
            self.agent.ID,
            f"[online] Executing '{op.task_id}'"
        )

        # ── REQUEST/TALK: inter-agent communication ───────────────
        if "REQUEST" in op.task_id or "TALK" in op.task_id:
            target_agent = op.params.get("target_agent", "BROADCAST")
            intent       = op.params.get("intent", op.task_id)

            global_trace.add_log(
                self.agent.ID,
                f"[online] Communication → speak() to {target_agent} "
                f"with live LKB (effects from prior operators included)"
            )

            negotiation_result = await self.agent.speak(
                recipient_id   = target_agent,
                need           = intent,
                performative   = "CFP",
                parent_trace_id= origin_node,
            )

            if (isinstance(negotiation_result, dict)
                    and negotiation_result.get("status") == "COMPLETED"):
                returned_data = negotiation_result.get("returned_data", {})
                for key, val in returned_data.items():
                    self.planner.lkb.update_param(key, val)
                global_trace.add_log(
                    self.agent.ID,
                    f"[online] Delegation to {target_agent} succeeded. LKB synced."
                )
                return True
            elif (isinstance(negotiation_result, dict)
                  and negotiation_result.get("status") == "IN_PROGRESS"):
                return True
            else:
                global_trace.add_log(
                    self.agent.ID,
                    f"[online] Negotiation rejected by {target_agent}."
                )
                return False

        # ── ③ Precondition check ─────────────────────────────────
        ok, failed_pre = op.check_preconditions(self.planner.lkb)
        if not ok:
            failure_key = f"{op.task_id}_failed"
            self.planner.lkb.update_param(failure_key, failed_pre)

            if self.learner:
                self.learner.record_failure(
                    op.task_id, failed_pre, self.planner.lkb
                )

            global_trace.add_log(
                self.agent.ID,
                f"[online] '{op.task_id}' BLOCKED — "
                f"precondition '{failed_pre}'. Writing '{failure_key}' to LKB."
            )

            # ④ Fire Observer for reactive replan
            if hasattr(self.agent, 'observer') and self.agent.observer:
                await self.agent.observer.on_update_received(
                    failure_key, failed_pre,
                    replan_depth=replan_depth + 1
                )
            return False

        # ── ③ Invoke ─────────────────────────────────────────────
        try:
            if hasattr(self.planner.lkb, 'state'):
                lkb_dict = dict(self.planner.lkb.state)
            elif hasattr(self.planner.lkb, 'get_all'):
                lkb_dict = self.planner.lkb.get_all()
            else:
                lkb_dict = {}

            context = {**op.params, **lkb_dict}
            result  = op.capability.invoke(self.agent, context)
            if hasattr(result, "__await__"):
                result = await result

            # ── ③ Apply effects ───────────────────────────────────
            failed_fx = op.apply_effects(self.planner.lkb, result)
            applied   = [e.name for e in op.effects if e.name not in failed_fx]
            if applied:
                global_trace.add_log(
                    self.agent.ID,
                    f"[online] '{op.task_id}' succeeded. Effects → LKB: {applied}"
                )
            return True

        except Exception as e:
            failure_key = f"{op.task_id}_error"
            self.planner.lkb.update_param(failure_key, str(e))
            global_trace.add_log(
                self.agent.ID,
                f"[online] '{op.task_id}' raised error: {e}"
            )
            if hasattr(self.agent, 'observer') and self.agent.observer:
                await self.agent.observer.on_update_received(
                    failure_key, str(e),
                    replan_depth=replan_depth + 1
                )
            return False

    async def _execute_plan(
        self,
        plan:         list,
        task_id:      str,
        origin_node,
        replan_depth: int
    ):
        """
        Walk the operator list sequentially.

        For each operator:
          STEP 1 — check_preconditions(lkb)          [feature ③]
          STEP 2 — invoke() + apply_effects(lkb)     [feature ③]
          ON FAIL → write "{op}_failed" to LKB
                  → fire observer.on_update_received  [feedback loop ④]
                  → Observer looks up recovery task
                  → calls _activate(recovery_task, depth+1)
        """

        for i, op in enumerate(plan):

            global_trace.add_log(
                self.agent.ID,
                f"[④] Executing operator {i+1}/{len(plan)}: '{op.task_id}'"
            )

            # ── Handle REQUEST/TALK: call speak() with live LKB ──
            # Communication operators are executed HERE (not during planning)
            # so that all prior effects have written to LKB first.
            # e.g. COMPUTE_OFFER writes offered_price before REQUEST_SELLER fires.
            if "REQUEST" in op.task_id or "TALK" in op.task_id:
                target_agent = op.params.get("target_agent", "BROADCAST")
                intent       = op.params.get("intent", op.task_id)

                global_trace.add_log(
                    self.agent.ID,
                    f"[④] Communication operator '{op.task_id}' → "
                    f"speak() to {target_agent} with live LKB"
                )

                negotiation_result = await self.agent.speak(
                    recipient_id   = target_agent,
                    need           = intent,
                    performative   = "CFP",
                    parent_trace_id= origin_node,
                )

                if (isinstance(negotiation_result, dict)
                        and negotiation_result.get("status") == "COMPLETED"):
                    returned_data = negotiation_result.get("returned_data", {})
                    for key, val in returned_data.items():
                        self.planner.lkb.update_param(key, val)
                    global_trace.add_log(
                        self.agent.ID,
                        f"[④] Delegation to {target_agent} succeeded. LKB synced."
                    )
                elif (isinstance(negotiation_result, dict)
                      and negotiation_result.get("status") == "IN_PROGRESS"):
                    global_trace.add_log(
                        self.agent.ID, "Negotiation in progress."
                    )
                else:
                    global_trace.add_log(
                        self.agent.ID,
                        f"[④] Negotiation rejected by {target_agent}. Stopping plan."
                    )
                    return   # stop execution — negotiation failed
                continue

            # ── STEP 1: Precondition check ───────────────────────
            ok, failed_pre = op.check_preconditions(self.planner.lkb)

            if not ok:
                failure_key   = f"{op.task_id}_failed"
                failure_value = failed_pre

                global_trace.add_log(
                    self.agent.ID,
                    f"[④] Operator '{op.task_id}' FAILED precondition "
                    f"'{failed_pre}'. Writing '{failure_key}' to LKB."
                )

                self.planner.lkb.update_param(failure_key, failure_value)

                # ⑤ Record runtime precondition failure for learning
                if self.learner:
                    self.learner.record_failure(
                        task_id         = op.task_id,
                        constraint_name = failed_pre,
                        lkb_at_failure  = self.planner.lkb
                    )
                    global_trace.add_log(
                        self.agent.ID,
                        f"[⑤] Learner recorded failure: "
                        f"task='{op.task_id}' constraint='{failed_pre}' "
                        f"(total={len(self.learner._load(self.learner._key(op.task_id, failed_pre)))})"
                    )

                global_trace.add_node(
                    label    = f"FAIL: {op.task_id} [{failed_pre}]",
                    agent_id = self.agent.ID,
                    node_type= "FAILURE"
                )

                if hasattr(self.agent, 'observer') and self.agent.observer:
                    global_trace.add_log(
                        self.agent.ID,
                        f"[④] Firing Observer → '{failure_key}' "
                        f"(replan depth={replan_depth + 1})"
                    )
                    await self.agent.observer.on_update_received(
                        failure_key,
                        failure_value,
                        replan_depth=replan_depth + 1
                    )
                else:
                    global_trace.add_log(
                        self.agent.ID,
                        f"[④] No observer. Failure '{failure_key}' recorded, no replan."
                    )
                return   # stop this plan; recovery runs via Observer

            # ── STEP 2: Invoke + apply effects ───────────────────
            try:
                # Build context from LKB — support both .state and ._params
                if hasattr(self.planner.lkb, 'state'):
                    lkb_dict = dict(self.planner.lkb.state)
                elif hasattr(self.planner.lkb, '_params'):
                    lkb_dict = dict(self.planner.lkb._params)
                elif hasattr(self.planner.lkb, 'get_all'):
                    lkb_dict = self.planner.lkb.get_all()
                else:
                    lkb_dict = {}

                context = {**op.params, **lkb_dict}

                result = op.capability.invoke(self.agent, context)
                if hasattr(result, "__await__"):
                    result = await result

                failed_effects = op.apply_effects(self.planner.lkb, result)

                applied = [e.name for e in op.effects if e.name not in failed_effects]
                if applied:
                    global_trace.add_log(
                        self.agent.ID,
                        f"[④] '{op.task_id}' succeeded. Effects → LKB: {applied}"
                    )
                if failed_effects:
                    global_trace.add_log(
                        self.agent.ID,
                        f"[④] WARNING: effects failed for '{op.task_id}': "
                        f"{failed_effects} (LKB may be partially stale)"
                    )

            except Exception as e:
                failure_key   = f"{op.task_id}_error"
                failure_value = str(e)

                global_trace.add_log(
                    self.agent.ID,
                    f"[④] Operator '{op.task_id}' raised error: {e}. "
                    f"Writing '{failure_key}' to LKB."
                )
                self.planner.lkb.update_param(failure_key, failure_value)

                if hasattr(self.agent, 'observer') and self.agent.observer:
                    await self.agent.observer.on_update_received(
                        failure_key,
                        failure_value,
                        replan_depth=replan_depth + 1
                    )
                return

        global_trace.add_log(
            self.agent.ID,
            f"[④] Execution complete. All {len(plan)} operators succeeded."
        )