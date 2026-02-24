class HTNSolver:
    def __init__(self, domain_methods, operator_registry, lkb):
        self.methods = domain_methods      # Dict: {task_id: [Method_Objects]}
        self.operators = operator_registry  # Dict: {task_id: Operator_Object}
        self.lkb = lkb                      # LocalKnowledgeBase instance

    def plan(self, tasks):
        # Base case: No more tasks to decompose
        if not tasks:
            return []

        current_task = tasks[0]
        remaining_tasks = tasks[1:]

        # 1. Try to decompose as a Compound Task (Method)
        if current_task in self.methods:
            for method in self.methods[current_task]:
                # Call the executable constraint function
                if method.constraint_fn(self.lkb):
                    # Recurse: replace high-level task with its subtasks
                    sub_plan = self.plan(method.subtasks + remaining_tasks)
                    if sub_plan is not None:
                        return sub_plan
        
        # 2. Try to resolve as a Primitive Task (Operator)
        if current_task in self.operators:
            op = self.operators[current_task]
            # Recursively solve the rest of the stack
            sub_plan = self.plan(remaining_tasks)
            if sub_plan is not None:
                return [op] + sub_plan
        
        # 3. Fail/Backtrack if no method or operator works
        return None