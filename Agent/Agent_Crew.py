from Agent.Core.Trace_Logger import global_trace

class AgentCrew:
    def __init__(self):
        self.agents = {}
    
    def add_agent(self, agent):
        self.agents[agent.ID] = agent
        # Connect the agent to the crew so it can speak back
        agent.crew = self
        print(f"[Crew] Agent {agent.ID} is now online.")

    def relay_planning_request(self, sender_id, recipient_id, nl_message, source_node_id):
        """
        Purely a router. Transfers the planning context from Agent A to Agent B.
        """
        if recipient_id in self.agents:
            # We call the recipient's specific planning entry point
            self.agents[recipient_id].accept_remote_planning(sender_id, nl_message, source_node_id)
        
        elif recipient_id == "BROADCAST":
            for aid, agent in self.agents.items():
                if aid != sender_id:
                    agent.accept_remote_planning(sender_id, nl_message, source_node_id)
    
        else:
            global_trace.add_log("SYSTEM", f"Planning Routing Failed: {recipient_id} Not Found")