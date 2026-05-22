from Agent.Core.Trace_Logger import global_trace
from Agent.Core.HTN_Elements import EffectApplicationError, PreconditionViolation

class HTNSolver:
    def __init__(self, domain_methods, operator_registry, lkb, agent_id, agent_ref, propagator=None, learner=None):
        self.methods = domain_methods      
        self.operators = operator_registry  
        self.lkb = lkb       
        self.agent_id = agent_id               
        self.agent_ref = agent_ref
        self.proaogator = propagator
        self.learner = learner


    async def plan(self, tasks, parent_node_id=None):
        """
        Recursively decompose `tasks` into a flat list of Operators.
 
        Returns list[Operator] on success, None on total failure.
        """
        # Base case: No more tasks to decompose
        if not tasks:
            return []

        current_task = tasks[0]
        remaining_tasks = tasks[1:]
        global_trace.add_log(self.agent_id,f"Processing Current Task - > {current_task}")

        # Check whether the Primitive or Compond
        is_primitive = current_task in self.operators
        is_compound = current_task in self.methods

        if not is_primitive and not is_compound:
            global_trace.add_log(self.agent_id, f"CRITICAL FAILURE: Task '{current_task}' is not defined in Methods or Operators.")
            return None
        
        current_node_id = global_trace.add_node(
            label=current_task,
            agent_id=self.agent_id,
            node_type="Primitive" if is_primitive else "Compound"
        )
        if parent_node_id:
            try:
                global_trace.add_edge(parent_node_id, current_node_id, label="Workflow Link")
            except Exception as e:
                global_trace.add_log("SYSTEM", f"GRAPH ERROR: {e}")

        if is_compound:
            result = await self._decompose_compound(current_task, remaining_tasks, current_node_id, parent_node_id)
            if result is not None:
                return result
            
        if is_primitive:
            return await self._resolve_primitive(current_task, remaining_tasks, current_node_id, parent_node_id)
        
        return None
    
    def _rank_methods(self, task_id: str) -> list:
        """
        Return the registered methods for `task_id` sorted by
        descending score against the current LKB state.
 
        Steps
        -----
        1. Fetch all methods registered for this task.
        2. Call method.score(lkb) on each — this is a pure LKB
           read defined per-method; no operators are touched.
        3. Sort by score descending.  Python's sort is stable, so
           methods with the same score keep their original order
           (preserves backward-compatible behaviour for unscored
           methods that all return 0.0).
        4. Log the ranking so the trace shows WHY a method won.
 
        The solver then iterates this ranked list and tries each
        method in order, backtracking on constraint failure or
        planning failure exactly as before.
        """

        candidates = self.methods.get(task_id, [])
        scored = []
        for method in candidates:
            s = method.score(self.lkb)
            scored.append((s, method))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        ranking_summary = "  |  ".join(
            f"{m.name}={s:.3f}" for s, m in scored
        )
        global_trace.add_log(
            self.agent_id,
            f"Ranked methods for '{task_id}': {ranking_summary}"
        )
 
        return [method for _, method in scored]
    
    def _propagate_before_recurse(self, method) -> tuple:
        """
        Run the ConstraintPropagator against method.subtasks BEFORE
        any recursion happens.
 
        Returns
        -------
        (feasible: bool, reason: str)
 
        feasible=True  → safe to recurse
        feasible=False → skip this method, reason explains why
 
        If no propagator is attached, always returns (True, "").
        """
        if self.propagator is None:
            return True, ""
 
        feasible, violations = self.propagator.propagate(
            method.subtasks, self.lkb
        )
 
        if not feasible:
            v = violations[0]   
            reason = (
                f"subtask '{v['task']}' violates constraint '{v['constraint']}'"
            )
            return False, reason
 
        return True, ""
    
    async def _decompose_compound(self, task_id, remaining_tasks, current_node_id, parent_node_id):
        """
        For each ranked method:
          [B1] Check method.constraint_fn  — original binary gate
          [B2] Run ConstraintPropagator    — pre-flight subtask check  ← NEW
          [B3] Recurse into subtasks
          [B4] Backtrack on failure
        """

        global_trace.add_log(self.agent_id,f"Compond task {task_id} - selecting decomposition method")

        ranked_methods = self._rank_methods(task_id)

        for method in ranked_methods:
            if not method.is_applicable(self.lkb):
                global_trace.add_log(self.agent_id, f"Method {method.name} skipped - constraint FAILED")

                if self.learner:
                    self.learner.record_failure(
                        task_id = method.target_task,
                        constraint_name = f"constraint_fn: {method.name}",
                        lkb_at_failure = self.lkb
                    )
                continue
            
            feasible, reason = self._propagate_before_recurse(method)
            if not feasible:
                global_trace.add_log(self.agent_id, f"Method {method.name} pruned - {reason} (Saved recursion into {len(method.subtasks)} subtasks)")
                if self.learner and self.propagator:
                    _, violations = self.propagator.propagate(method.subtasks, self.lkb)
                    for v in violations:
                        self.learner.record_failure(
                            task_id         = v["task"],
                            constraint_name = v["constraint"],
                            lkb_at_failure  = self.lkb
                        )

                continue

            current_score = method.score(self.lkb)

            global_trace.add_log(self.agent_id, f"Applying method -> {method.name} | (Score = {current_score:.3f}) for task {task_id}")

            if parent_node_id:
                try:
                    global_trace.add_edge(
                        parent_node_id, current_node_id, label=method.name
                    )

                except Exception as e:
                    global_trace.add_log("SYSTEM", f"GRAPH ERROR {e}")

            sub_plan = await self.plan(
                method.subtasks, parent_node_id=current_node_id
            )

            if sub_plan is not None:
                remaining_plan = await self.plan(
                    remaining_tasks, parent_node_id=parent_node_id
                )

                if remaining_plan is not None:
                    return sub_plan + remaining_plan
            
            global_trace.add_log(
                self.agent_id,
                f"Method {method.name} subtask planning failed - backtracking"
            )
        
        global_trace.add_log(
            self.agent_id,
            f"No viable method found for {task_id} - propagrating failure"
        )

        return None
    
    async def _execute_operator(self, op, context: dict = None) -> dict:
        """
        Execute a single Operator through the full lifecycle:
 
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
 
        
        ok, failed_pre = op.check_preconditions(self.lkb)
        if not ok:
            global_trace.add_log(
                self.agent_id,
                f"[OP] Operator '{op.task_id}' BLOCKED — "
                f"precondition '{failed_pre}' FAILED at execution time"
            )
            raise PreconditionViolation(op.task_id, failed_pre)
 
        pre_count = len(op.preconditions)
        if pre_count > 0:
            global_trace.add_log(
                self.agent_id,
                f"[OP] Operator '{op.task_id}' — "
                f"{pre_count} precondition(s) PASSED ✓"
            )
 
        global_trace.add_log(
            self.agent_id,
            f"[OP] Invoking '{op.task_id}'"
        )
        result = op.capability.invoke(self.agent_ref, context)

        if hasattr(result, "__await__"):
            result = await result
 
        global_trace.add_log(
            self.agent_id,
            f"[OP] '{op.task_id}' invoked successfully"
        )

        effects_failed = op.apply_effects(self.lkb, result)
 
        applied_names = [e.name for e in op.effects if e.name not in effects_failed]
        if applied_names:
            global_trace.add_log(
                self.agent_id,
                f"[OP] Effects applied to LKB: {applied_names}"
            )
        if effects_failed:
            global_trace.add_log(
                self.agent_id,
                f"[OP] WARNING — effects FAILED (LKB may be stale): {effects_failed}"
            )
 
        return {
            "result":          result,
            "effects_applied": applied_names,
            "effects_failed":  effects_failed,
        }

    
    async def _resolve_primitive(self, task_id, remaining_tasks, current_node_id, parent_node_id):
        """
        Execute a primitive operator directly.
        TALK / REQUEST operators trigger cross-agent negotiation.
        All other operators are queued as-is for the executor.
        """

        op = self.operators[task_id]

        if 'REQUEST' in op.task_id or 'TALK' in op.task_id:
            target_agent = op.params.get("target_agent", "BROADCAST")
            intent       = op.params.get("intent", task_id)
 
            global_trace.add_log(
                self.agent_id,
                f"Initiating negotiation with {target_agent} for '{intent}'"
            )
 
            negotiation_result = await self.agent_ref.speak(
                recipient_id   = target_agent,
                content        = intent,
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
                    self.agent_id,
                    "Negotiation in progress — staying silent in trace."
                )
 
            else:
                global_trace.add_log(
                    self.agent_id,
                    "Negotiation limit reached or rejected. Backtracking."
                )
                return None
        else:
            pass
                
 
        if parent_node_id:
            global_trace.add_edge(parent_node_id, current_node_id, label="Atomic Step")
 
        sub_plan = await self.plan(remaining_tasks, parent_node_id=parent_node_id)
        if sub_plan is not None:
            return [op] + sub_plan
 
        return None





        # # 1. Try to decompose as a Compound Task (Method)
        # if is_compound:
        #     global_trace.add_log(self.agent_id, f"Identified method for task decomposition")
        #     for method in self.methods[current_task]:
        #         # Call the executable constraint function
        #         if method.constraint_fn(self.lkb):
        #             global_trace.add_log(self.agent_id, f"Decomposing {current_task} using {method.name}")
                
        #             # Adding Edge to the Subtasks
        #             if parent_node_id:
        #                 try:
        #                     global_trace.add_edge(parent_node_id, current_node_id, label=method.name)
        #                 except Exception as e:
        #                     global_trace.add_log("SYSTEM", f"GRAPH ERROR: {e}")

        #             sub_plan = await self.plan(method.subtasks, parent_node_id=current_node_id)
        #             if sub_plan is not None:
        #                 remaining_plan_part = await self.plan(remaining_tasks, parent_node_id=parent_node_id)
        #                 if remaining_plan_part is not None:
        #                     return sub_plan + remaining_plan_part
        #         else:
        #             global_trace.add_log(self.agent_id, f"Method {method.name} failed constraints for {current_task}")

        # # 2. Try to resolve as a Primitive Task (Operator)
        # if is_primitive:
        #     op = self.operators[current_task]
        
        #     # Logic for cross-agent graph construction
        #     if 'REQUEST' in op.task_id or 'TALK' in op.task_id:
        #         target_agent = op.params.get("target_agent", 'BROADCAST')
        #         intent = op.params.get("intent", current_task)

        #         global_trace.add_log(self.agent_id, f"Initializing negotiation with {target_agent} for {intent}")
                
        #         negotitation_result = await self.agent_ref.speak(
        #             recipient_id = target_agent,
        #             content = intent,
        #             performative = "CFP",
        #             parent_trace_id = current_node_id
        #         )

        #         if isinstance(negotitation_result, dict) and negotitation_result.get("status") == "COMPLETED":
        #             returned_data = negotitation_result.get("returned_data", {})
        #             for key, val in returned_data.items():
        #                 self.lkb.update_param(key,val)

        #             global_trace.add_log(self.agent_id, f"Delegation to  {target_agent} successful. LKB synced")
        #             bridge_node_id = global_trace.add_node(f"Success: {intent}", target_agent, "COMMUNICATION")
        #             global_trace.add_edge(current_node_id, bridge_node_id, label="Synced Result")
        #         elif isinstance(negotitation_result, dict) and negotitation_result.get("status") == "IN_PROGRESS":
        #             global_trace.add_log(self.agent_id, "Negotiation in progress... staying silent in trace.")
        #         else:
        #             global_trace.add_log(self.agent_id, f"Negotiation limit reached or rejected. Backtracking.")
        #             return None



        #     if parent_node_id:
        #         global_trace.add_edge(parent_node_id, current_node_id, label="Atomic Step")
            
        #     sub_plan = await self.plan(remaining_tasks, parent_node_id=parent_node_id)
        #     if sub_plan is not None:
        #         return [op] + sub_plan

        # return None
       