from Agent.Core.Trace_Logger import global_trace

class AgentCrew:
    def __init__(self):
        self.agents = {}
    
    def add_agent(self, agent):
        self.agents[agent.ID] = agent
        agent.crew = self

    async def relay_planning_request(self, sender_id, recipient_id, message_packet, parent_trace_id=None):
        """
        FACILITATOR: Transfers negotiation packets and return the response.
        This allows for the recursive 'A talks to B, B talks back to A' loop
        """
        if recipient_id in self.agents:
            # We await the recipient's autonomous decision
            # This will return either an 'EXECUTE' status or a 'COUNTER' packet
            response = await self.agents[recipient_id].accept_remote_planning(message_packet, parent_trace_id)
            return response
        
        elif recipient_id == "BROADCAST":
            responses = []
            for aid, agent in self.agents.items():
                if aid != sender_id:
                    resp = await agent.accept_remote_planning(message_packet, parent_trace_id=parent_trace_id)
                    responses.append(resp)
    
            return responses
        else:
            global_trace.add_log("SYSTEM", f"Planning Routing Failed: {recipient_id} Not Found")