from Agent.Core.Trace_Logger import global_trace
class AgentCrew:
    def __init__(self):
        self.agents = {}
    
    def add_agent(self, agent):
        self.agents[agent.ID] = agent
        agent.crew = self
        print(f"[Crew] Agent {agent.ID} is now online.")
    
    def dispatch_message(self, sender_id, reciepient_id, content, parent_node_id=None):
        if reciepient_id in self.agents:
            reciepient = self.agents[reciepient_id]
            reciepient.inbox.append({
                "from": sender_id,
                "msg": content
            })

            reciepient.comm_module.record_incoming(sender_id, content)
            print(f"[Crew] Delivery Success: {sender_id} -> {reciepient_id}")
            msg_node_id = global_trace.add_node(
                label=f"MSG: {sender_id} -> {reciepient_id}", 
                node_type="COMMUNICATION"
            )
            if parent_node_id:
                global_trace.add_edge(parent_node_id, msg_node_id)
            
            
            reciepient.trigger._activate("PROCESS_INCOMING_MESSAGE", priority=5, origin_node=parent_node_id)
            global_trace.add_log(sender_id, f"Sent coordination message to {receiver_id}")
        else:
            print(f"[Crew] Delivery Failed: Recipient '{reciepient_id}' is not in this crew.")
    
    def broadcast(self, sender_id, content, parent_node_id = None):
        print(f"[Crew] Global Broadcast from {sender_id}")
        for agent_id in self.agents:
            if agent_id != sender_id:
                self.dispatch_message(sender_id, agent_id, content, parent_node_id)