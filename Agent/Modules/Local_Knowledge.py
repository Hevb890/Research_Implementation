from typing import dict

class LocalKnowledgeBase:
    def __init__(self, agent_id: str, initial_state: dict = None):
        self.agent_id = agent_id
        self.state = initial_state or {}
        self.pending_requests = {}

    def update_param(self, var_name, value):
        """Called by the Observer to keep local facts fresh."""
        self.state[var_name] = value

    def get_param(self, var_name, default=None):
        return self.state.get(var_name, default)

    def set_pending(self, corr_id, target_param):
        self.pending_requests[corr_id] = target_param
        
    def get_status(self):
        """Returns a string summary for the LLM to understand context."""
        return ", ".join([f"{k}: {v}" for k, v in self.state.items()])
    
    def get_all(self) -> dict:
        return self.state