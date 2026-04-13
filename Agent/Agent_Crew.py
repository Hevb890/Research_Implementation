from Agent.Core.Trace_Logger import global_trace

class AgentCrew:
    def __init__(self):
        self.agents = {}
    
    def add_agent(self, agent):
        self.agents[agent.ID] = agent
        # Connect the agent to the crew so it can speak back
        agent.crew = self
        print(f"[Crew] Agent {agent.ID} is now online.")
    
    def dispatch_message(self, sender_id, recipient_id, content, parent_node_id=None):
        """
        Routes messages between agents and triggers the recipient's internal logic.
        """
        if recipient_id in self.agents:
            self.agents[recipient_id].handle_incoming(sender_id, content)
            
            global_trace.add_log(sender_id, f"Delivered coordination message to {recipient_id}")
        
        elif recipient_id == "BROADCAST":
            self.broadcast(sender_id, content, parent_node_id)
            
        else:
            print(f"[Crew] Delivery Failed: Recipient '{recipient_id}' not found.")
    
    def broadcast(self, sender_id, content, parent_node_id=None):
        """Sends a message to every agent EXCEPT the sender."""
        # Use a list of keys to avoid 'dictionary changed size during iteration' errors
        for aid, agent in self.agents.items():
            if aid != sender_id:
                agent.handle_incoming(sender_id, content)
        