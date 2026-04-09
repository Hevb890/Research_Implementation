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
        """The callback function registered in the World Model."""
        # 1. Update the private LKB first
        self.lkb.update_param(var_name, new_value)
        
        # 2. Check if this variable is something agent trak
        if var_name in self.subscriptions:
            task_id, priority = self.subscriptions[var_name]

            # 3. Triggering Condition Check
            is_triggered = False
            if self.conditional_function:
                is_triggered = self.conditional_function(var_name, new_value)
            
            if is_triggered:
                # Add node to graph for visual tracing
                origin_id = global_trace.add_node(
                    label=f"Event: {var_name} set to {new_value}", 
                    node_type="ENVIRONMENT"
                )
                global_trace.add_log(self.agent_id, f"Observed {var_name}={new_value}. Triggering {task_id}")
                self.triggering_module._activate(task_id, priority, origin_node=origin_id)
            else:
                global_trace.add_log(self.agent_id, f"Observed {var_name}={new_value}. But No Triggering Condition are met.")

    def is_subscribed(self, param_name):
        return param_name in self.subscriptions
    
    
        