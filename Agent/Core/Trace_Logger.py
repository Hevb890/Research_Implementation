import uuid
import time
import networkx as nx

class TraceLogger:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.logs = []

    def clear_all(self):
        self.logs = []
        self.graph = nx.DiGraph()
    
    def add_node(self, label, agent_id, node_type):
        node_id = str(uuid.uuid4())[:8]
        self.graph.add_node(node_id, label=label, agent=agent_id, type=node_type)
        return node_id
    
    def add_edge(self, source, target, label) -> None:
        self.graph.add_edge(source, target, label=label)

    def add_log(self, agent_id, message) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.logs.append({"timestamp": timestamp, "agent": agent_id, "text": message})
        if len(self.logs) > 50: self.logs.pop(0)
    
    def get_agent_logs(self, agent_id):
        return[l for l in self.logs if l["agent"] == agent_id]
    
    def get_all_logs(self):
        return self.logs
    
    def get_graph_json(self):
        """Converts NetworkX graph to a JSON format for the PreviewBox."""
        nodes = []
        for node_id, data in self.graph.nodes(data=True):
            nodes.append({
                "data": {
                    "id": str(node_id),
                    "label": data.get("label", str(node_id)),
                    "agent": data.get("agent_id", "Unknown"),
                    "type": data.get("node_type", "Task")
                }
            })
            
        edges = []
        for u, v, data in self.graph.edges(data=True):
            edges.append({
                "data": {
                    "source": str(u),
                    "target": str(v),
                    "label": data.get("label", "")
                }
            })
            
        return {"nodes": nodes, "edges": edges}

global_trace = TraceLogger()