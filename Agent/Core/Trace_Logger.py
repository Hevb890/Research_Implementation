import uuid
import time

class TraceLogger:
    def __init__(self):
        self.nodes = []
        self.edges = []
        self.logs = []
    
    def add_node(self, label, node_type):
        node_id = str(uuid.uuid4())[:8]
        self.nodes.append({"id": node_id, "label": label, "type": node_type})
        return node_id
    
    def add_edge(self, source, target, label="") -> None:
        if source and target:
            self.edges.append({"source": source, "label": label, "target":target})

    def add_log(self, agent_id, message) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.logs.append({"timestamp": timestamp, "agent": agent_id, "text": message})
        if len(self.logs) > 50: self.logs.pop(0)
    
    def get_agent_logs(self, agent_id):
        return[l for l in self.logs if l["agent"] == agent_id]

global_trace = TraceLogger()