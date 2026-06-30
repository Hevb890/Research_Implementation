from Agent.Core.Trace_Logger import global_trace

class AgentCrew:
    def __init__(self):
        self.agents = {}
    
    def add_agent(self, agent):
        self.agents[agent.ID] = agent
        agent.crew = self

    async def relay_planning_request(self, sender_id, recipient_id, message_packet, parent_trace_id=None):
        if recipient_id in self.agents:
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