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

            # ── UNIFIED PLANNING PROCESS ─────────────────────────
            # plan() is a single recursive process that does:
            #   - Task decomposition  (select method via DMS + CP)
            #   - Operator execution  (precondition → invoke → effects)
            #   - Communication       (speak() for REQUEST/TALK operators)
            # All three happen inline as the recursion unfolds.
            # TriggeringModule simply starts the process and handles
            # top-level success/failure.
            success = await self.planner.plan([task_id], parent_node_id=origin_node)

            if success:
                global_trace.add_log(
                    self.agent.ID,
                    f"[Trigger] '{task_id}' completed successfully."
                )
            else:
                global_trace.add_log(
                    self.agent.ID,
                    f"[Trigger] '{task_id}' failed or produced no result."
                )

        except Exception as e:
            global_trace.add_log("SYSTEM", f"Error in TriggeringModule._activate: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self.active_tasks.discard(task_id)