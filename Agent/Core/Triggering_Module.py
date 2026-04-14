from Agent.Core.Trace_Logger import global_trace

class TriggeringModule:
    def __init__(self, htn_planner, agent):
        self.planner = htn_planner
        self.agent = agent
        # Tracking active tasks is still useful to prevent infinite planning loops
        self.active_tasks = set() 

    def _activate(self, task_id, origin_node=None):
        """
        SYNCHRONOUS ENTRY POINT:
        Starts the planning process for a specific High-Level Task.
        """
        if task_id in self.active_tasks:
            return
        
        try:
            self.active_tasks.add(task_id)
            global_trace.add_log(self.agent.ID, f"Triggering Global Plan for: {task_id}")
            
            # 1. Start the recursive planning process.
            # We pass the origin_node (e.g., a Bridge Node) to the solver.
            plan = self.planner.plan([task_id], parent_node_id=origin_node)
            
            if plan:
                global_trace.add_log(self.agent.ID, f"Graph Construction Complete for {task_id}.")
            else:
                global_trace.add_log(self.agent.ID, f"Planning Failed for {task_id}.")
                
        except Exception as e:
            global_trace.add_log("System", f"Error during Planning Trigger: {str(e)}")
        
        finally:
            self.active_tasks.remove(task_id)