from Agent.Core.Trace_Logger import global_trace

class TriggeringModule:
    def __init__(self, htn_planner, agent, max_replan_depth: int = 3):
        self.planner = htn_planner
        self.agent = agent
        self.active_tasks = set() 
        self.max_replan_depth = max_replan_depth


    async def evaluate_and_trigger(self, context, origin_node):
        """
        Infer which high-level task to run from the current context
        using ChromaDB vector search (agent.collection), then hand
        off to _activate() which owns planning + execution + replanning.
 
        This is the EXTERNAL entry point called by the Observer.
        It always starts at replan_depth=0.
 
        Parameters
        ----------
        context     : any  - current LKB state / observation dict
        origin_node : str  - trace graph parent node id
        """

        global_trace.add_log(self.agent.ID, "Starting Inferencing to Identify a Suitable Task")
        search_results = self.agent.collection.query(
           query_texts=[str(context)],
           n_results=1
        )
        metadatas = search_results.get('metadatas', [[]])[0]
        if not metadatas:
            global_trace.add_log(
                self.agent.ID, 
                "RAG Search returned no results. Cannot select task."
            )
            return
        
        selected_task = metadatas[0].get('task_id')

        if not selected_task:
            global_trace.add_log(
                self.agent.ID,
                "RAG Search had no task_id in metadata. Cannot select task"
            )
            return
        
        global_trace.add_log(
            self.agent.ID,
            f"RAG selected task: {selected_task}. Handing off to planning."
        )

        await self._activate(selected_task, origin_node, replan_depth=0)

    async def _activate(self, task_id: str, origin_node, replan_depth: int = 0):
        """
        Plan for task_id and execute the resulting operator list.
 
        Parameters
        ----------
        task_id      : str - task to plan for (selected by RAG or recovery)
        origin_node  : str - trace graph parent node id
        replan_depth : int - recursion depth guard 
        """

        if replan_depth > self.max_replan_depth:
            global_trace.add_log(
                self.agent.ID, 
                f"Max replan depth {self.max_replan_depth} is reached for {task_id}, stopping."
            )
            return
        if task_id in self.active_tasks:
            global_trace.add_log(
                self.agent.ID,
                f"Task {task_id} already active. Skipping duplicate trigger."
            )
            return
        
        try:
            self.active_tasks.add(task_id)

            depth_label = f" [replan #{replan_depth}]" if replan_depth > 0 else ""
            global_trace.add_log(
                self.agent.ID,
                f"Triggering plan for: '{task_id}'{depth_label}"
            )
 
            plan = await self.planner.plan([task_id], parent_node_id=origin_node)
 
            if not plan:
                global_trace.add_log(
                    self.agent.ID,
                    f" Planning produced no operators for '{task_id}'."
                )
                return
 
            global_trace.add_log(
                self.agent.ID,
                f"Plan built ({len(plan)} operators). Entering execution phase."
            )
 
            await self._execute_plan(plan, task_id, origin_node, replan_depth)
 
        except Exception as e:
            global_trace.add_log("SYSTEM", f"Error in TriggeringModule._activate: {e}")
            import traceback
            traceback.print_exc()
 
        finally:
            self.active_tasks.discard(task_id)

        
    async def _execute_plan(self, plan: str, task_id: str, origin_node, replan_depth: int):
        """
        Walk the operator list sequentially.
 
        For each operator:
          STEP 1 — check_preconditions(lkb)         
          STEP 2 — invoke() + apply_effects(lkb)    
          ON FAIL → write "{op}_failed" to LKB
                  → fire observer.on_update_received  
                  → Observer looks up recovery task
                  → calls _activate(recovery_task, depth+1)
        """
 
        for i, op in enumerate(plan):
 
            global_trace.add_log(
                self.agent.ID,
                f"Executing operator {i+1}/{len(plan)}: '{op.task_id}'"
            )
 
            ok, failed_pre = op.check_preconditions(self.planner.lkb)
 
            if not ok:
                failure_key   = f"{op.task_id}_failed"
                failure_value = failed_pre
 
                global_trace.add_log(
                    self.agent.ID,
                    f"Operator '{op.task_id}' FAILED precondition "
                    f"'{failed_pre}'. Writing '{failure_key}' to LKB."
                )
 
                self.planner.lkb.update_param(failure_key, failure_value)

                if self.learner:
                    self.learner.record_failure(
                        task_id         = op.task_id,
                        constraint_name = failed_pre,
                        lkb_at_failure  = self.planner.lkb
                    )
                    global_trace.add_log(
                        self.agent.ID,
                        f"Learner recorded failure: "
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
                        f"Firing Observer → '{failure_key}' "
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
                        f"No observer. Failure '{failure_key}' recorded, no replan."
                    )
                return   
 
          
            try:
                context = {
                    **op.params,
                    **dict(
                        self.planner.lkb._params
                        if hasattr(self.planner.lkb, '_params') else {}
                    )
                }
 
                result = op.capability.invoke(self.agent, context)
                if hasattr(result, "__await__"):
                    result = await result
 
                failed_effects = op.apply_effects(self.planner.lkb, result)
 
                applied = [e.name for e in op.effects if e.name not in failed_effects]
                if applied:
                    global_trace.add_log(
                        self.agent.ID,
                        f"'{op.task_id}' succeeded. Effects → LKB: {applied}"
                    )
                if failed_effects:
                    global_trace.add_log(
                        self.agent.ID,
                        f"WARNING: effects failed for '{op.task_id}': "
                        f"{failed_effects} (LKB may be partially stale)"
                    )
 
            except Exception as e:
                failure_key   = f"{op.task_id}_error"
                failure_value = str(e)
 
                global_trace.add_log(
                    self.agent.ID,
                    f"Operator '{op.task_id}' raised error: {e}. "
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
            f" Execution complete. All {len(plan)} operators succeeded."
        )
