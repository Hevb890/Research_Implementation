class HTNPanner:
    def __init__(self, methods, operators):
        self.methods = methods
        self.operators = operators
    
    def plan(self, task, state):
        if self.is_primitive(task):
            pass # Apply Operator
        else:
            pass # Decompose Logic

    # Logic for task decomposition
    def decompose(self, task, state):
        # Get Applicable methods (for now as a constant)
        applicable_methods = "For testing Purposes"

        for methods in applicable_methods:
            if self.check_preconditions(methods, state): # check this
                plan = []
                for subtasks in methods["subtasks"]:
                    subplan = self.plan(subtasks, state)
                    if subplan is None:
                        break
                    plan.extend(subplan)
            else:
                return plan
        return None




