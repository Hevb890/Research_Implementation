import uuid
from Agent.Core.Trace_Logger import global_trace

class Observer:
    def __init__(self, agent_id, triggering_module, lkb, conditional_function):
        self.agent_id = agent_id
        self.triggering_module = triggering_module
        self.lkb = lkb
        self.conditional_function = conditional_function
        # Format: { "variable_name": ("htn_task_id", priority) }
        self.subscriptions = {}

    def on_update_received(self, var_name, new_value):
        """
        The entry point for Environment-Driven Planning.
        """
        # 1. Update the Local Knowledge Base
        self.lkb.update_param(var_name, new_value)
        
        # 2. Check if the agent is monitoring this variable
        if var_name in self.subscriptions:
            task_id, priority = self.subscriptions[var_name]

            # 3. Evaluate the Triggering Condition
            is_triggered = False
            if self.conditional_function:
                is_triggered = self.conditional_function(var_name, new_value)
            
            if is_triggered:
                # RESEARCH LOGIC: Create the starting point of the graph trace
                # This shows the plan was 'Born' from an environmental event.
                
                event_node_id = global_trace.add_node(
                    label=f"ENV_CHANGE: {var_name}={new_value}", 
                    agent_id=self.agent_id,
                    node_type="ENVIRONMENT"
                )
                
                global_trace.add_log(self.agent_id, f"Observation triggered planning for {task_id}")

                # 4. Trigger the Planning Phase
                # We pass event_node_id as the origin_node so the HTN tree 
                # attaches to this environmental event.
                self.triggering_module._activate(task_id, event_node_id)
                return {
                    "message": "Success"
                }
            else:
                global_trace.add_log(self.agent_id, f"Observation {var_name} updated, but planning constraints not met.")
                return {
                    "message": "Error"
                }

    def subscribe(self, var_name, task_id, priority=10):
        """Helper to register interests."""
        self.subscriptions[var_name] = (task_id, priority)