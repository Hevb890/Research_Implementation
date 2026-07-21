from Agent.Core.Trace_Logger import global_trace

class HTNSolver:

    def __init__(
        self,
        domain_methods,
        operator_registry,
        lkb,
        agent_id,
        agent_ref,
        propagator=None,       
        learner=None           
    ):
        self.methods    = domain_methods
        self.operators  = operator_registry
        self.lkb        = agent_ref.lkb
        self.agent_id   = agent_id
        self.agent_ref  = agent_ref
        self.propagator = propagator
        self.learner    = learner   

    async def plan(self, tasks, parent_node_id=None):
        if not tasks:
            return True   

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

    

    def _select_methods(self, task_id: str) -> list:
        candidates = self.methods.get(task_id, [])
        if not candidates:
            []
        names = [m.name for m in candidates]
        global_trace.add_log(
            self.agent_id,
            f"[HTN] Method candidates for '{task_id}' "
            f"(declaration order): {names}"
        )
        return candidates


   

    def _propagate_before_recurse(self, method) -> tuple:
        if self.propagator is None:
            return True, ""

        feasible, violations = self.propagator.propagate(method.subtasks, self.lkb)
        if not feasible:
            v = violations[0]
            reason = f"subtask '{v['task']}' violates constraint '{v['constraint']}'"
            return False, reason
        return True, ""

   
    async def _decompose_compound(
        self, task_id, remaining_tasks, current_node_id, parent_node_id
    ):
        global_trace.add_log(
            self.agent_id,
            f"Compound task '{task_id}' — selecting decomposition method"
        )

        selected_methods = self._select_methods(task_id)

        for method in selected_methods:
            if not method.is_applicable(self.lkb):
                global_trace.add_log(
                    self.agent_id,
                    f"Method '{method.name}' skipped — constraint_fn FAILED"
                )
                if self.learner:
                    self.learner.record_failure(
                        task_id         = method.target_task,
                        constraint_name = f"constraint_fn:{method.name}",
                        lkb_at_failure  = self.lkb
                    )
                continue

            feasible, reason = self._propagate_before_recurse(method)
            if not feasible:
                global_trace.add_log(
                    self.agent_id,
                    f"Method '{method.name}' pruned — {reason} "
                    f"(saved recursion into {len(method.subtasks)} subtasks)"
                )
                if self.learner and self.propagator:
                    _, violations = self.propagator.propagate(method.subtasks, self.lkb)
                    for v in violations:
                        self.learner.record_failure(
                            task_id         = v["task"],
                            constraint_name = v["constraint"],
                            lkb_at_failure  = self.lkb
                        )
                continue

     
            global_trace.add_log(
                    self.agent_id,
                    f"[HTN] Applying method '{method.name}'  [CP] subtasks pre-validated ✓"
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

            global_trace.add_log(
                self.agent_id,
                f"[HTN] Method '{method.name}' subtask planning failed — backtracking"
            )

        global_trace.add_log(
            self.agent_id,
            f"[HTN][CP] No viable method found for '{task_id}'"
        )
        return False



    async def _resolve_primitive(
        self, task_id, remaining_tasks, current_node_id, parent_node_id
    ):
        op = self.operators[task_id]
        if 'REQUEST' in op.task_id or 'TALK' in op.task_id:
            ok, failed_pre = op.check_preconditions(self.agent_ref.lkb)
            if not ok:
                global_trace.add_log(
                    self.agent_id,
                    f"REQUEST '{task_id}' precondition FAILED: {failed_pre} — cascade halted"
                )
                self.lkb.update_param(f"{op.task_id}_failed", failed_pre)
                return False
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
            elif (isinstance(negotiation_result, dict) and negotiation_result.get("status") == "HALTED_WITH_NO_AGENT"):
                global_trace.add_log(
                    self.agent_id, "Halts the operation with unavailable receipient agent"
                )
                return None
            else:
                global_trace.add_log(
                    self.agent_id, "Negotiation rejected. Backtracking."
                )
                return None

        ok, failed_pre = op.check_preconditions(self.agent_ref.lkb)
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


        if parent_node_id:
            global_trace.add_edge(parent_node_id, current_node_id, label="Atomic Step")

        return await self.plan(remaining_tasks, parent_node_id=parent_node_id)