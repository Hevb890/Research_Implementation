from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from Agent.Core.Trace_Logger import global_trace
from domain_logic import *
import time

app = FastAPI()

# Enable CORS so your React app can talk to the Python app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class EnvUpdate(BaseModel):
    var_name: str
    value: int

@app.post("/update-env")
async def update_env(data: EnvUpdate):
    # This calls your Observer's update received method!
    print(data)
    global_trace.clear_all()
    _ = await agent_stock.observer.on_update_received(data.var_name, data.value)
    time.sleep(5)
    return {
        "status": "simulation_complete",
        "logs": global_trace.get_all_logs(),
        "graph": global_trace.get_graph_json()
    }

