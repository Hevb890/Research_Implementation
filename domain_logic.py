from Agent.Core.HTN_Elements import Capability, Method, Operator
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase
from Agent.Agent_Entity import Agent
from Agent.Agent_Crew import AgentCrew
from Agent.Modules.Communication_Module import CommunicationModule
from dotenv import load_dotenv
import os

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL_ID = os.getenv("GEMINI_MODEL_ID")

# --- 1. PRECONDITION FUNCTIONS ---

def is_stock_below_threshold(lkb):
    current = lkb.get_param("item_sku_101")
    threshold = lkb.get_param("threshold")
    return current < threshold

def is_vendor_available(lkb):
    # Negotiation trigger: if budget is low, Gemini might negotiate even if vendor is True
    return lkb.get_param("vendor_active") == True and lkb.get_param("budget", 1000) > 0

def is_warehouse_ready(lkb):
    return lkb.get_param("warehouse_space") == "AVAILABLE"

# --- 2. SHARED INFRASTRUCTURE ---

comm_module = CommunicationModule(api_key=GEMINI_API_KEY, model_id=GEMINI_MODEL_ID)

# Capabilities (Acting as our 'API' Interface definitions)
cap_comm = Capability("CommModule", lambda a, c, **k: True, "Gemini_RAG_Negotiator")
cap_inv = Capability("InventoryDB", lambda a, c, **k: True, "Local_SQL_Stub")
cap_proc = Capability("ProcurementAPI", lambda a, c, **k: True, "Vendor_Portal_Stub")

# --- 3. AGENT DEFINITIONS ---

# STOCK_BOT: The Monitor 
# Added 'budget' to allow for autonomous financial negotiation
stock_lkb = LocalKnowledgeBase("STOCK_BOT", {
    "item_sku_101": 4, 
    "threshold": 5, 
    "budget": 500,  # Negotiation constraint
    "reorder_status": "NONE"
})

stock_methods = {
    "MONITOR_STOCK": [
        Method("Inventory_Check_Loop", "MONITOR_STOCK", ["CHECK_INVENTORY", "HANDLE_LOW_STOCK"], 
               lambda lkb: True, sop="Verify stock levels against safety thresholds.")
    ],
    "HANDLE_LOW_STOCK": [
        Method("Trigger_Replenishment", "HANDLE_LOW_STOCK", ["TAG_LOW_STOCK", "REQUEST_PROCUREMENT"], 
               is_stock_below_threshold, sop="Initiate negotiation with Procurement for stock replenishment."),
        Method("Stock_Healthy", "HANDLE_LOW_STOCK", [], lambda lkb: True, sop="No action needed.")
    ]
}

stock_ops = {
    "CHECK_INVENTORY": Operator("CHECK_INVENTORY", cap_inv),
    "TAG_LOW_STOCK": Operator("TAG_LOW_STOCK", cap_inv),
    # UPDATED: Uses the TALK protocol name as discussed
    "REQUEST_PROCUREMENT": Operator("TALK:REQUEST:REPLENISH_STOCK", cap_comm, {"target_agent": "PROCUREMENT_BOT"})
}

# PROCUREMENT_BOT: The Buyer
# Added 'max_unit_price' to trigger counter-proposals if the deal is too expensive
proc_lkb = LocalKnowledgeBase("PROCUREMENT_BOT", {
    "vendor_active": True,
    "max_unit_price": 50  # If Stock_Bot offers more, Proc_Bot will COUNTER
})

proc_methods = {
    "REPLENISH_STOCK": [
        Method("Vendor_Purchase", "REPLENISH_STOCK", ["PLACE_VENDOR_ORDER", "NOTIFY_LOGISTICS"], 
               is_vendor_available, sop="Negotiate with vendor and notify Logistics of the agreed reception.")
    ]
}

proc_ops = {
    "PLACE_VENDOR_ORDER": Operator("PLACE_VENDOR_ORDER", cap_proc),
    "NOTIFY_LOGISTICS": Operator("TALK:REQUEST:PREPARE_RECEPTION", cap_comm, {"target_agent": "LOGISTICS_BOT"})
}

# LOGISTICS_BOT: The Receiver
log_lkb = LocalKnowledgeBase("LOGISTICS_BOT", {
    "warehouse_space": "AVAILABLE",
    "available_bins": 10
})

log_methods = {
    "PREPARE_RECEPTION": [
        Method(
            "Warehouse_Setup", 
            "PREPARE_RECEPTION", 
            ["ALLOCATE_SPACE", "GEN_LABEL"], 
            is_warehouse_ready, 
            sop="Autonomously decide if reception is possible and allocate space."
        )
    ]
}

log_ops = {
    "ALLOCATE_SPACE": Operator("ALLOCATE_SHELF_SPACE", cap_inv),
    "GEN_LABEL": Operator("GENERATE_INBOUND_LABEL", cap_inv)
}

# --- 4. AGENT INITIALIZATION ---

agent_stock = Agent(
    ID="STOCK_BOT",
    lkb=stock_lkb,
    methods=stock_methods,
    operators=stock_ops,
    trigger_func=lambda var, val: var == "item_sku_101",
    comm_module=comm_module
)

agent_proc = Agent(
    ID="PROCUREMENT_BOT",
    lkb=proc_lkb,
    methods=proc_methods,
    operators=proc_ops,
    trigger_func=lambda v, val: False,
    comm_module=comm_module
)

agent_log = Agent(
    ID="LOGISTICS_BOT",
    lkb=log_lkb,
    methods=log_methods,
    operators=log_ops,
    trigger_func=lambda v, val: False,
    comm_module=comm_module
)

my_crew = AgentCrew()
my_crew.add_agent(agent_stock)
my_crew.add_agent(agent_proc)
my_crew.add_agent(agent_log)

agent_stock.observer.subscriptions = {"item_sku_101": ("MONITOR_STOCK", 1)}