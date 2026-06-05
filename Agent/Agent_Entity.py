from Agent.Core.Universal_Solver import HTNSolver
from Agent.Core.Triggering_Module import TriggeringModule
from Agent.Core.Observer_Module import Observer
from Agent.Core.Trace_Logger import global_trace
from Agent.Modules.Task_Vector_Store import registry


class Agent:
    """
    WHAT CHANGED FROM THE ORIGINAL AND WHY
    ════════════════════════════════════════

    1. objective parameter (NEW)
       Every agent now declares a BDI-style objective — its "desire"
       component. This is passed to CommunicationModule so the agent
       reasons from its goal structure, not from text similarity.

    2. tool_schemas auto-collected from operators (NEW)
       At construction, we collect the tool_schema from every Operator
       and Method and pass them to CommunicationModule.
       Operators  → primitive tools (single step schemas)
       Methods    → compound tools (goal-level schemas)
       Both are registered as Gemini FunctionDeclarations so Gemini
       can select at the right granularity (step vs full pipeline).

    3. speak() calls build_situation_message (CHANGED)
       No longer calls generate_message() with a task name in `content`.
       Instead calls build_situation_message() with:
         - lkb_state: the sender's current beliefs
         - need:      a natural language description of what is needed
                      — NO task name, NO internal system vocabulary
       This is the A2A/FIPA pattern: communicate situation, not instruction.

    4. accept_remote_planning() calls evaluate_situation_with_tools (CHANGED)
       No longer calls interpret_incoming() which does RAG text matching.
       Instead calls evaluate_situation_with_tools() which uses Gemini
       function calling with the agent's declared objective as system_instruction.
       The LLM autonomously identifies the right operator from the
       situation context — not from the sender's task vocabulary.

    Backward compatibility:
       CommunicationModule.generate_message() and interpret_incoming()
       are kept as shims that call the new methods. Existing code that
       has not been updated to pass objective/need will still run.
    """

    def __init__(
        self,
        ID,
        lkb,
        methods,
        operators,
        trigger_func,
        comm_module,
        propagator = None,   # ② ConstraintPropagator
        learner    = None,   # ⑤ ConstraintLearner
        objective  = None,   # NEW — AgentObjective (BDI desire component)
    ):
        self.ID  = ID
        self.lkb = lkb
        self.crew = None

        self.planner = HTNSolver(
            methods,
            operators,
            lkb,
            self.ID,
            self,
            propagator = propagator,
            learner    = learner,
        )

        self.trigger     = TriggeringModule(self.planner, self)
        self.observer    = Observer(self.ID, self.trigger, self.lkb, trigger_func)
        self.comm_module = comm_module

        self.current_high_level_task = None
        self.is_waiting = False

        # Decentralized Knowledge Repo
        self.collection = registry.initialize_agent_repo(self)

        # ── Wire objective + tool schemas into comm module ─────────────
        # Collect tool_schema from Operators (primitive/step level) and
        # from Methods (compound/goal level) and pass both to the comm
        # module. CommunicationModule registers them as Gemini
        # FunctionDeclarations so Gemini selects the right granularity.
        self.objective = objective or {}
        obj_dict = (
            objective.to_dict()
            if hasattr(objective, "to_dict")
            else dict(objective or {})
        )
        # ── Collect primitive schemas from Operators ──────────────────
        # Each Operator.tool_schema describes a SINGLE STEP.
        op_schemas = {
            op.tool_schema["name"]: op.tool_schema
            for op in operators.values()
            if hasattr(op, "tool_schema") and op.tool_schema is not None
        }

        # ── Collect compound schemas from Methods ──────────────────────
        # Each Method.tool_schema describes a FULL GOAL (pipeline).
        # We deduplicate by target_task — if the same target_task has
        # multiple Methods (e.g. full_fulfilment + backorder_fulfilment),
        # the first registered one's schema is used as the tool description
        # since we want one tool per compound goal, not one per method variant.
        method_schemas = {}
        for method_list in methods.values():
            for method in (method_list if isinstance(method_list, list)
                           else [method_list]):
                if not hasattr(method, "tool_schema"):
                    continue
                schema = method.tool_schema
                name   = schema.get("name") if schema else None
                if name and name not in method_schemas:
                    method_schemas[name] = schema

        comm_module.set_agent_context(
            objective        = obj_dict,
            tool_schemas     = list(op_schemas.values()),     # primitive
            compound_schemas = list(method_schemas.values()), # compound
        )

    # ══════════════════════════════════════════════════════════════════
    # SENDER SIDE — speak()
    # ══════════════════════════════════════════════════════════════════

    async def speak(
        self,
        recipient_id,
        need,                    # CHANGED: was 'content' (task name)
                                 # now 'need' (situation description)
        performative    = "CFP",
        parent_trace_id = None,
    ):
        """
        Initiate or continue a negotiation dialogue.

        CHANGED from original:
          Original: content = task_name (e.g. "RESERVE_STOCK")
                    → Agent A tells Agent B what to do
          New:      need = situation description
                          (e.g. "inventory commitment for confirmed order")
                    → Agent A describes what it needs
                    → Agent B autonomously decides what to do

        The LKB state is included automatically — no need to pass
        constraints separately.
        """
        if performative in ["CFP", "PROPOSE"]:
            self.is_waiting = True
        else:
            self.is_waiting = False

        message_packet = self.comm_module.build_situation_message(
            sender_id    = self.ID,
            receiver_id  = recipient_id,
            performative = performative,
            lkb_state    = self.lkb.get_all(),
            need         = need,
        )

        if self.crew:
            return await self.crew.relay_planning_request(
                self.ID, recipient_id, message_packet,
                parent_trace_id = parent_trace_id,
            )
        return message_packet

    # ══════════════════════════════════════════════════════════════════
    # RECEIVER SIDE — accept_remote_planning()
    # ══════════════════════════════════════════════════════════════════

    async def accept_remote_planning(
        self, incoming_packet: dict, parent_trace_id=None
    ):
        """
        Handle an incoming situation message from another agent.

        CHANGED from original:
          Original: interpret_incoming() does RAG text matching to find
                    a task, then Gemini decides EXECUTE/COUNTER/REJECT
                    based on text similarity to task descriptions.
                    → Task allocation driven by language similarity

          New:      evaluate_situation_with_tools() presents the situation
                    to Gemini with this agent's objective as system_instruction
                    and all operators+methods as Gemini FunctionDeclarations.
                    Gemini selects the tool autonomously based on:
                      - the incoming situation context
                      - this agent's declared objective
                      - each FunctionDeclaration description
                    → Task allocation driven by Gemini objective reasoning

        The rest of the method (EXECUTE → _activate, COUNTER → speak,
        REJECT → log) is unchanged — the decision format is compatible.
        """
        global_trace.add_log(
            self.ID,
            f"Received {incoming_packet.get('performative','?')} "
            f"from {incoming_packet.get('sender','?')}"
        )

        # ── Autonomous decision via objective + tool calling ───────────
        decision_data = self.comm_module.evaluate_situation_with_tools(
            receiver_id     = self.ID,
            incoming_packet = incoming_packet,
            local_lkb       = self.lkb.get_all(),
        )

        decision = decision_data.get("decision")
        reason   = decision_data.get("reason")

        # ── EXECUTE ────────────────────────────────────────────────────
        if decision == "EXECUTE":
            task_id = decision_data.get("htn_task_id")

            # If Gemini tool selection returned no task_id, fall back to
            # the first registered compound method for this agent.
            # Phase 1 confirmed EXECUTE is appropriate — we just need a task.
            if not task_id:
                if hasattr(self, "planner") and self.planner.methods:
                    task_id = next(iter(self.planner.methods))
                    global_trace.add_log(
                        self.ID,
                        f"[accept] task_id was None — falling back to "
                        f"first registered method: '{task_id}'"
                    )

            # Write tool call arguments into LKB so operators can read them
            tool_args = decision_data.get("tool_call_args") or {}
            for k, v in tool_args.items():
                self.lkb.update_param(k, v)

            # Also write the situation context from the incoming packet
            # so key values (e.g. offered_price, product_id) are available
            # to the receiver's operators via their preconditions.
            situation_ctx = incoming_packet.get("situation", {}).get("context", {})
            written_keys  = []
            for k, v in situation_ctx.items():
                if self.lkb.get_param(k) is None:
                    self.lkb.update_param(k, v)
                    written_keys.append(k)
            if written_keys:
                global_trace.add_log(
                    self.ID,
                    f"[accept] Written from situation context to LKB: {written_keys}"
                )

            if self.current_high_level_task == task_id:
                global_trace.add_log(
                    self.ID,
                    f"RECURSION PREVENTED: Task {task_id} already in progress."
                )
                return {"status": "IN_PROGRESS", "reason": "Task already executing."}

            task_level = decision_data.get("task_level", "compound")
            self.current_high_level_task = task_id
            global_trace.add_log(
                self.ID,
                f"Decision: EXECUTE. "
                f"Autonomously identified: {task_id} [{task_level}]. "
                f"Reason: {reason}"
            )
            # task_level is informational — _activate() handles both
            # compound (HTN decomposition) and primitive (direct execution)
            # through the same TriggeringModule._execute_plan() path.
            # The planner checks operators first, then methods, so the
            # right path is always taken regardless of task_level.

            await self.trigger._activate(
                task_id      = task_id,
                origin_node  = parent_trace_id,
                replan_depth = 0,
            )

            self.current_high_level_task = None

            if self.lkb.get_param(f"{task_id}_failed"):
                return {
                    "decision": "EXECUTE",
                    "status":   "FAILED",
                    "reason":   f"Execution failed: "
                                f"{self.lkb.get_param(f'{task_id}_failed')}",
                }

            return {
                "decision":      "EXECUTE",
                "status":        "COMPLETED",
                "reason":        reason,
                "returned_data": self.lkb.get_all(),
            }

        # ── COUNTER ────────────────────────────────────────────────────
        elif decision == "COUNTER":
            counter = decision_data.get("counter_proposal") or {}
            global_trace.add_log(
                self.ID,
                f"Decision: COUNTER. Reason: {reason}. Terms: {counter}"
            )
            # Build a counter situation message (not a task name)
            counter_need = (
                counter.get("proposed_terms")
                or f"Counter proposal: {json.dumps(counter)}"
            )
            return await self.speak(
                recipient_id    = incoming_packet["sender"],
                need            = counter_need,
                performative    = "PROPOSE",
                parent_trace_id = parent_trace_id,
            )

        # ── REJECT ─────────────────────────────────────────────────────
        elif decision == "REJECT":
            global_trace.add_log(
                self.ID,
                f"Decision: REJECT. Reason: {reason}"
            )
            self.current_high_level_task = None
            return {"status": "rejected", "reason": reason}

        # ── Fallback ───────────────────────────────────────────────────
        self.current_high_level_task = None
        return {"status": "unknown_decision", "reason": str(decision_data)}


import json  # needed for counter_need formatting above