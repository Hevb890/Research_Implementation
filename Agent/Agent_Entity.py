from Agent.Core.Universal_Solver import HTNSolver
from Agent.Core.Triggering_Module import TriggeringModule
from Agent.Core.Observer_Module import Observer
from Agent.Core.Trace_Logger import global_trace
from Agent.Modules.Task_Vector_Store import registry


class Agent:
    def __init__(
        self,
        ID,
        lkb,
        methods,
        operators,
        trigger_func,
        comm_module,
        propagator = None,   
        learner    = None,  
        objective  = None,  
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


        self.collection = registry.initialize_agent_repo(self)
        self.objective = objective or {}
        obj_dict = (
            objective.to_dict()
            if hasattr(objective, "to_dict")
            else dict(objective or {})
        )

        op_schemas = {
            op.tool_schema["name"]: op.tool_schema
            for op in operators.values()
            if hasattr(op, "tool_schema") and op.tool_schema is not None
        }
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
            tool_schemas     = list(op_schemas.values()),     
            compound_schemas = list(method_schemas.values()), 
        )

    async def speak(
        self,
        recipient_id,
        need,                   
        performative    = "CFP",
        parent_trace_id = None,
    ):
        if performative in ["CFP", "PROPOSE"]:
            self.is_waiting = True
        else:
            self.is_waiting = False

        if self.crew and recipient_id not in self.crew.agents:
            global_trace.add_log(
                self.ID,
                f"[Speak] {recipient_id} not found in crew — cascade halts naturally"
            )
            return {
                "status": "HALTED_WITH_NO_AGENT",
                "reason": f"{recipient_id} is not in crew"
            }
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

    async def accept_remote_planning(
        self, incoming_packet: dict, parent_trace_id=None
    ):
        global_trace.add_log(
            self.ID,
            f"Received {incoming_packet.get('performative','?')} "
            f"from {incoming_packet.get('sender','?')}"
        )

        decision_data = self.comm_module.evaluate_situation_with_tools(
            receiver_id     = self.ID,
            incoming_packet = incoming_packet,
            local_lkb       = self.lkb.get_all(),
        )

        decision = decision_data.get("decision")
        reason   = decision_data.get("reason")

        if decision == "EXECUTE":
            task_id = decision_data.get("htn_task_id")

            if not task_id:
                if hasattr(self, "planner") and self.planner.methods:
                    task_id = next(iter(self.planner.methods))
                    global_trace.add_log(
                        self.ID,
                        f"[accept] task_id was None — falling back to "
                        f"first registered method: '{task_id}'"
                    )

            tool_args = decision_data.get("tool_call_args") or {}
            for k, v in tool_args.items():
                self.lkb.update_param(k, v)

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

        elif decision == "COUNTER":
            counter = decision_data.get("counter_proposal") or {}
            global_trace.add_log(
                self.ID,
                f"Decision: COUNTER. Reason: {reason}. Terms: {counter}"
            )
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

        elif decision == "REJECT":
            global_trace.add_log(
                self.ID,
                f"Decision: REJECT. Reason: {reason}"
            )
            self.current_high_level_task = None
            return {"status": "rejected", "reason": reason}

        self.current_high_level_task = None
        return {"status": "unknown_decision", "reason": str(decision_data)}


import json 