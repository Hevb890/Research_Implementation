class HTNSolver:
    def __init__(self, domain_methods, operator_registry, lkb):
        self.methods = domain_methods
        self.operators = operator_registry
        self.lkb = lkb

    def plan(self, tasks):
        if not tasks:
            return []
        current_task = tasks[0]
        remaining_tasks = tasks[1:]

        if current_task in self.methods:
            for method in self.methods[current_task]:
                if method.constraints(self.lkb):
                    sub_plan = self.plan(method.subtasks + remaining_tasks)
                    if sub_plan is not None:
                        return sub_plan
        
        if current_task is self.operators:
            op = self.operators[current_task]
            return [op] + self.plan(remaining_tasks)
        
        return None

