import uuid
class TraceLogger:
    def __init__(self):
        self.nodes = []
        self.edges = []
    
    def add_node(self, label, node_type):
        node_id = str(uuid.uuid4())[:8]
        self.nodes.append({"id": node_id, "label": label, "type": node_type})
        return node_id
    
    def add_edge(self, source, target, label=""):
        if source and target:
            self.edges.append({"source": source, "label": label, "target":target})

global_trace = TraceLogger()