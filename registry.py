from World_Model import WorldModel
from Agent.Agent_Crew import AgentCrew
from Agent.Agent_Entity import Agent
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase
from domain_logic import METHODS, OPS
from dotenv import load_dotenv
import os

load_dotenv()
# API Keys
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_ID = os.getenv("GEMINI_MODEL_ID")

# 1. Initialize shared infrastructure
world = WorldModel({"inventory": 10, "order_placed": False})
crew = AgentCrew()

# 2. Create and Register Agents
def bootstrap_agents():
    # Sales Agent
    sales_lkb = LocalKnowledgeBase("Sales_Bot", {"inventory": 10})
    sales_agent = Agent("Sales_Bot", API_KEY, MODEL_ID, sales_lkb, METHODS, OPS)
    crew.add_agent(sales_agent)
    
    # Warehouse Agent
    wh_lkb = LocalKnowledgeBase("Warehouse_Bot", {"bins_ready": True})
    wh_agent = Agent("Warehouse_Bot", API_KEY, MODEL_ID, wh_lkb, METHODS, OPS)
    crew.add_agent(wh_agent)

    # 3. Setup Subscriptions
    world.subscribe("inventory", sales_agent.observer.on_update_received)
    sales_agent.observer.subscriptions["inventory"] = ("HANDLE_OUT_OF_STOCK", 1)
    
    world.subscribe("order_placed", sales_agent.observer.on_update_received)
    sales_agent.observer.subscriptions["order_placed"] = ("HANDLE_ORDER", 2)

bootstrap_agents()