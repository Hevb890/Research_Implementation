from Agent.Core.Trace_Logger import global_trace

class Observer:
    def __init__(self, agent_id, triggering_module, lkb):
        self.agent_id = agent_id
        self.triggering_module = triggering_module
        self.lkb = lkb
        # Format: { "variable_name": ("htn_task_id", priority) }
        self.subscriptions = {}

    def on_update_received(self, var_name, new_value):
        """The callback function registered in the World Model."""
        # 1. Update the private LKB first
        self.lkb.update_param(var_name, new_value)
        
        # 2. Check if this change should trigger a Plan
        if var_name in self.subscriptions:
            task_id, priority = self.subscriptions[var_name]
            origin_id = global_trace.add_node(
                label=f"Event: {var_name} set to {new_value}", 
                node_type="ENVIRONMENT"
            )
        
            global_trace.add_log(self.agent_id, f"Observed {var_name}={new_value}. Triggering {task_id}")
            self.triggering_module._activate(task_id, priority, origin_node=origin_id)

    def is_subscribed(self, param_name):
        return param_name in self.subscriptions