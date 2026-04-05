from Agent.Core.Trace_Logger import global_trace

class HTNSolver:
    def __init__(self, domain_methods, operator_registry, lkb, agent_id):
        self.methods = domain_methods      
        self.operators = operator_registry  
        self.lkb = lkb       
        self.agent_id = agent_id               

    def plan(self, tasks):
        # Base case: No more tasks to decompose
        if not tasks:
            return []

        current_task = tasks[0]
        global_trace.add_log(self.agent_id,f"Processing Current Task - > {current_task}")
        remaining_tasks = tasks[1:]

        # 1. Try to decompose as a Compound Task (Method)
        if current_task in self.methods:
            global_trace.add_log(self.agent_id, f"Identified method for task decomposition")
            for method in self.methods[current_task]:
                # Call the executable constraint function
                if method.constraint_fn(self.lkb):
                    global_trace.add_log(self.agent_id, f"Decomposing {current_task} using {method.name}")
                    sub_plan = self.plan(method.subtasks + remaining_tasks)
                    if sub_plan is not None:
                        return sub_plan
        
        # 2. Try to resolve as a Primitive Task (Operator)
        if current_task in self.operators:
            op = self.operators[current_task]
            global_trace.add_log(self.agent_id, f"Resolved primitive task: {current_task}")
            # Recursively solve the rest of the stack
            sub_plan = self.plan(remaining_tasks)
            if sub_plan is not None:
                return [op] + sub_plan
        
        # 3. Fail/Backtrack if no method or operator works
        global_trace.add_log(self.agent_id, f"Backtracking: No valid path for {current_task}")
        return None