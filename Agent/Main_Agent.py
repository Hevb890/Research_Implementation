from Core.Universal_Solver import HTNSolver
from Core.Base_Models import Method, Operator

class LocalKnowledgeBase:
    def __init__(self, status):
        self.status = status
    def get_status(self):
        return self.status
    
class Agent:
    def __init__(self, ID, lkb):
        self.ID = ID
        self.lkb = lkb
        self.planner = HTNSolver(Method, Operator, lkb)

    def run_planner(self, high_level_task):
        plan = self.planner.plan([high_level_task])
        return plan
    