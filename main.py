from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
from registry import crew, world
from Agent.Core.Trace_Logger import global_trace

app = FastAPI(title="HTN Multi-Agent E-Commerce")

# --- Request Models ---
class SliderUpdate(BaseModel):
    param_name: str
    value: int | bool

class AgentMessage(BaseModel):
    agent_id: str
    message: str

# --- Endpoints ---

@app.get("/")
def read_root():
    return {"status": "Active", "agents": list(crew.agents.keys())}

class Update(BaseModel):
    param: str
    value: int | bool

@app.post("/update-world")
async def update_world(data: Update):
    # This starts the chain reaction
    world.update_parameter(data.param, data.value)
    return {"status": "Processing Cascade"}

@app.get("/global-plan")
def get_plan():
    # Returns the merged graph of all agents' partial plans
    return {
        "nodes": global_trace.nodes,
        "edges": global_trace.edges
    }

@app.get("/agent/{agent_id}/status")
def get_agent_status(agent_id: str):
    """Check what is inside an agent's Local Knowledge Base and Inbox."""
    if agent_id not in crew.agents:
        raise HTTPException(status_code=404, detail="Agent not found")
    
    agent = crew.agents[agent_id]
    return {
        "id": agent.ID,
        "lkb": agent.lkb.state,
        "inbox": agent.inbox,
        "outbox": agent.comm_module.channels
    }