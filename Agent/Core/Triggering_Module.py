from Agent.Core.Trace_Logger import global_trace

class TriggeringModule:
    def __init__(self, htn_planner, agent):
        self.planner = htn_planner
        self.agent = agent
        self.active_tasks = set() 

    async def _activate(self, task_id, origin_node):
        """
        ASYNCHRONOUS ENTRY POINT:
        Starts the planning process for a specific High-Level Task.
        """
        if task_id in self.active_tasks:
            global_trace.add_log(self.agent.ID, f"Task {task_id} already active. Skipping.")
            return
        
        try:
            self.active_tasks.add(task_id)
            global_trace.add_log(self.agent.ID, f"Triggering Global Plan for: {task_id}")
            
            # 1. AWAIT the recursive planning process.
            # This is critical because the solver now involves async communication loops.
            plan = await self.planner.plan([task_id], parent_node_id=origin_node)
            
            if plan:
                global_trace.add_log(self.agent.ID, f"Graph Construction Complete for {task_id}.")
            else:
                global_trace.add_log(self.agent.ID, f"Planning Failed for {task_id}.")
                
        except Exception as e:
            global_trace.add_log("System", f"Error during Planning Trigger: {str(e)}")
            # For debugging the specific coroutine issue
            import traceback
            traceback.print_exc()
        
        finally:
            self.active_tasks.remove(task_id)

