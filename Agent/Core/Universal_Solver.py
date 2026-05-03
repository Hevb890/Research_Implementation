from Agent.Core.Trace_Logger import global_trace

class HTNSolver:
    def __init__(self, domain_methods, operator_registry, lkb, agent_id, agent_ref):
        self.methods = domain_methods      
        self.operators = operator_registry  
        self.lkb = lkb       
        self.agent_id = agent_id               
        self.agent_ref = agent_ref

    async def plan(self, tasks, parent_node_id=None):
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

        # 1. Try to decompose as a Compound Task (Method)
        if is_compound:
            global_trace.add_log(self.agent_id, f"Identified method for task decomposition")
            for method in self.methods[current_task]:
                # Call the executable constraint function
                if method.constraint_fn(self.lkb):
                    global_trace.add_log(self.agent_id, f"Decomposing {current_task} using {method.name}")
                
                    # Adding Edge to the Subtasks
                    if parent_node_id:
                        try:
                            global_trace.add_edge(parent_node_id, current_node_id, label=method.name)
                        except Exception as e:
                            global_trace.add_log("SYSTEM", f"GRAPH ERROR: {e}")

                    sub_plan = await self.plan(method.subtasks, parent_node_id=current_node_id)
                    if sub_plan is not None:
                        remaining_plan_part = await self.plan(remaining_tasks, parent_node_id=parent_node_id)
                        if remaining_plan_part is not None:
                            return sub_plan + remaining_plan_part
                else:
                    global_trace.add_log(self.agent_id, f"Method {method.name} failed constraints for {current_task}")

        # 2. Try to resolve as a Primitive Task (Operator)
        if is_primitive:
            op = self.operators[current_task]
        
            # Logic for cross-agent graph construction
            if 'REQUEST' in op.task_id or 'TALK' in op.task_id:
                target_agent = op.params.get("target_agent", 'BROADCAST')
                intent = op.params.get("intent", current_task)

                global_trace.add_log(self.agent_id, f"Initializing negotiation with {target_agent} for {intent}")
                
                negotitation_result = await self.agent_ref.speak(
                    recipient_id = target_agent,
                    content = intent,
                    performative = "CFP",
                    parent_trace_id = current_node_id
                )

                if isinstance(negotitation_result, dict) and negotitation_result.get("status") == "COMPLETED":
                    returned_data = negotitation_result.get("returned_data", {})
                    for key, val in returned_data.items():
                        self.lkb.update_param(key,val)

                    global_trace.add_log(self.agent_id, f"Delegation to  {target_agent} successful. LKB synced")
                    bridge_node_id = global_trace.add_node(f"Success: {intent}", target_agent, "COMMUNICATION")
                    global_trace.add_edge(current_node_id, bridge_node_id, label="Synced Result")
                elif isinstance(negotitation_result, dict) and negotitation_result.get("status") == "IN_PROGRESS":
                    global_trace.add_log(self.agent_id, "Negotiation in progress... staying silent in trace.")
                else:
                    global_trace.add_log(self.agent_id, f"Negotiation limit reached or rejected. Backtracking.")
                    return None



            if parent_node_id:
                global_trace.add_edge(parent_node_id, current_node_id, label="Atomic Step")
            
            sub_plan = await self.plan(remaining_tasks, parent_node_id=parent_node_id)
            if sub_plan is not None:
                return [op] + sub_plan

        return None
       