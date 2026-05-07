from Agent.Core.Trace_Logger import global_trace

class TriggeringModule:
    def __init__(self, htn_planner, agent):
        self.planner = htn_planner
        self.agent = agent
        self.active_tasks = set() 

    # async def _activate(self, task_id, origin_node):
    #     """
    #     ASYNCHRONOUS ENTRY POINT:
    #     Starts the planning process for a specific High-Level Task.
    #     """
    #     if task_id in self.active_tasks:
    #         global_trace.add_log(self.agent.ID, f"Task {task_id} already active. Skipping.")
    #         return
        
    #     try:
    #         self.active_tasks.add(task_id)
    #         global_trace.add_log(self.agent.ID, f"Triggering Global Plan for: {task_id}")
            
    #         # 1. AWAIT the recursive planning process.
    #         # This is critical because the solver now involves async communication loops.
    #         plan = await self.planner.plan([task_id], parent_node_id=origin_node)
            
    #         if plan:
    #             global_trace.add_log(self.agent.ID, f"Graph Construction Complete for {task_id}.")
    #         else:
    #             global_trace.add_log(self.agent.ID, f"Planning Failed for {task_id}.")
                
    #     except Exception as e:
    #         global_trace.add_log("System", f"Error during Planning Trigger: {str(e)}")
    #         # For debugging the specific coroutine issue
    #         import traceback
    #         traceback.print_exc()
        
    #     finally:
    #         self.active_tasks.remove(task_id)

    async def evaluate_and_trigger(self, context, origin_node):
        global_trace.add_log(self.agent.ID, "Starting Inferencing to Identify a Suitable Task")
        search_results = self.agent.collection.query(
           query_texts=[str(context)],
           n_results=1
        )
        metadatas = search_results.get('metadatas', [[]])[0]
        if metadatas:
            selected_task = metadatas[0].get('task_id')
            self.active_tasks.add(selected_task)
            global_trace.add_log(self.agent.ID, f"Triggering plan for the task: {selected_task}")

            try:
                plan = await self.planner.plan([selected_task], parent_node_id=origin_node)
                if plan:
                    global_trace.add_log(self.agent.ID, f"Graph Construction Complete for {selected_task}.")
                else:
                    global_trace.add_log(self.agent.ID, f"Planning Failed for {selected_task}.")
            except Exception as e:
                global_trace.add_log("System", f"Error during Planning Trigger: {str(e)}")
                # For debugging the specific coroutine issue
                import traceback
                traceback.print_exc()
            finally:
                self.active_tasks.remove(selected_task)