from Agent.Core.Universal_Solver import HTNSolver

class LocalKnowledgeBase:
    def __init__(self, status):
        self.status = status
    def get_status(self):
        return self.status
    
class Agent:
    def __init__(self, ID, lkb, methods, operators):
        self.ID = ID
        self.lkb = lkb
        self.planner = HTNSolver(methods, operators, lkb)

    def run_planner(self, high_level_task):
        print(f"\n--- Agent {self.ID} Planning for: {high_level_task} ---")
        plan = self.planner.plan([high_level_task])
        
        if plan:
            print(f"Plan constructed successfully with {len(plan)} steps.")
            return plan
        else:
            print("Planning failed. No valid decomposition found for current LKB state.")
            return None

