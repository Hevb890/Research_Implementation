class Operator:
    def __init__(self, name, constraint_fn, execution_fn):
        self.name = name
        self.constraint_fn = constraint_fn 
        self.execution_fn = execution_fn #Execution Logic
