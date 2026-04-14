from Agent.Core.Trace_Logger import global_trace

class HTNSolver:
    def __init__(self, domain_methods, operator_registry, lkb, agent_id, agent_ref):
        self.methods = domain_methods      
        self.operators = operator_registry  
        self.lkb = lkb       
        self.agent_id = agent_id               
        self.agent_ref = agent_ref

    def plan(self, tasks, parent_node_id=None):
        # Base case: No more tasks to decompose
        if not tasks:
            return []

        current_task = tasks[0]
        global_trace.add_log(self.agent_id,f"Processing Current Task - > {current_task}")
        remaining_tasks = tasks[1:]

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

        # 1. Try to decompose as a Compound Task (Method)
        if current_task in self.methods:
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

                    sub_plan = self.plan(method.subtasks, parent_node_id=current_node_id)
                    if sub_plan is not None:
                        remaining_plan_part = self.plan(remaining_tasks, parent_node_id=parent_node_id)
                        if remaining_plan_part is not None:
                            return sub_plan + remaining_plan_part
                else:
                    global_trace.add_log(self.agent_id, f"Method {method.name} failed constraints for {current_task}")

        # 2. Try to resolve as a Primitive Task (Operator)
        if current_task in self.operators:
            op = self.operators[current_task]
            
            # Logic for cross-agent graph construction
            if 'REQUEST' in current_task or 'DELEGATE' in current_task:
                target_agent = op.params.get("target_agent", 'BROADCAST')
                intent = op.params.get("intent", current_task)
                msg_content = self.agent_ref.speak(target_agent, intent)

                if target_agent != 'BROADCAST' and self.agent_ref and self.agent_ref.crew:
                    bridge_node_id = global_trace.add_node(f"Message: {intent}", target_agent, "COMMUNICATION")
                    global_trace.add_edge(current_node_id, bridge_node_id, label=f"Message to agent -> {target_agent}")
                    
                    if self.agent_ref.crew:
                        self.agent_ref.crew.relay_planning_request(
                            sender_id=self.agent_id,
                            recipient_id=target_agent,
                            nl_message=msg_content,
                            source_node_id = bridge_node_id
                        )

            if parent_node_id:
                global_trace.add_edge(parent_node_id, current_node_id, label="Atomic Step")

            global_trace.add_log(self.agent_id, f"Resolved primitive task: {current_task}")
            # Recursively solve the rest of the stack
            sub_plan = self.plan(remaining_tasks, parent_node_id=parent_node_id)
            if sub_plan is not None:
                return [op] + sub_plan
        
        # 3. Fail/Backtrack if no method or operator works
        global_trace.add_log(self.agent_id, f"Backtracking: No valid path for {current_task}")
        return None