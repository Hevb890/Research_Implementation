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

# --- 1. PRECONDITION FUNCTIONS (Replaces Lambdas) ---

def is_stock_below_threshold(lkb):
    """Checks if SKU 101 needs replenishment."""
    current = lkb.get_param("item_sku_101")
    threshold = lkb.get_param("threshold")
    return current < threshold

def is_vendor_available(lkb):
    """Checks if the vendor portal is active."""
    return lkb.get_param("vendor_active") == True

def is_warehouse_ready(lkb):
    """Checks for available shelf space."""
    return lkb.get_param("warehouse_space") == "AVAILABLE"

# --- 2. SHARED INFRASTRUCTURE ---

# Initialize Gemini Communication (Replace with your actual API key)
comm_module = CommunicationModule(api_key=GEMINI_API_KEY, model_id=GEMINI_MODEL_ID)

cap_comm = Capability("CommModule", lambda a, c, **k: True, "Gemini_RAG")
cap_inv = Capability("InventoryDB", lambda a, c, **k: True, "SQL_Module")
cap_proc = Capability("ProcurementAPI", lambda a, c, **k: True, "Vendor_Portal")

# --- 3. AGENT DEFINITIONS ---

# STOCK_BOT: The Monitor
stock_lkb = LocalKnowledgeBase("STOCK_BOT", {
    "item_sku_101": 4, 
    "threshold": 5, 
    "reorder_status": "NONE"
})

stock_methods = {
    "MONITOR_STOCK": [
        Method("Inventory_Check_Loop", "MONITOR_STOCK", ["CHECK_INVENTORY", "HANDLE_LOW_STOCK"], 
               lambda lkb: True, sop="Verify stock levels against safety thresholds.")
    ],
    "HANDLE_LOW_STOCK": [
        Method("Trigger_Replenishment", "HANDLE_LOW_STOCK", ["TAG_LOW_STOCK", "REQUEST_PROCUREMENT"], 
               is_stock_below_threshold, sop="Request vendor reorder via Procurement Bot if stock is low."),
        Method("Stock_Healthy", "HANDLE_LOW_STOCK", [], lambda lkb: True, sop="No action needed.")
    ]
}

stock_ops = {
    "CHECK_INVENTORY": Operator("CHECK_INVENTORY", cap_inv),
    "TAG_LOW_STOCK": Operator("TAG_LOW_STOCK", cap_inv),
    "REQUEST_PROCUREMENT": Operator("TALK:REQUEST:REPLENISH_STOCK", cap_comm, {"target_agent": "PROCUREMENT_BOT"})
}

# PROCUREMENT_BOT: The Buyer
proc_lkb = LocalKnowledgeBase("PROCUREMENT_BOT", {"vendor_active": True})
proc_methods = {
    "REPLENISH_STOCK": [
        Method("Vendor_Purchase", "REPLENISH_STOCK", ["PLACE_VENDOR_ORDER", "NOTIFY_LOGISTICS"], 
               is_vendor_available, sop="Notify Logistics to prepare reception.")
    ]
}

proc_ops = {
    "PLACE_VENDOR_ORDER": Operator("PLACE_VENDOR_ORDER", cap_proc),
    "NOTIFY_LOGISTICS": Operator("TALK:REQUEST:PREPARE_RECEPTION", cap_comm, {"target_agent": "LOGISTICS_BOT"})
}

# LOGISTICS_BOT: The Receiver
log_lkb = LocalKnowledgeBase("LOGISTICS_BOT", {"warehouse_space": "AVAILABLE"})
log_methods = {
    "PREPARE_RECEPTION": [
        Method(
            "Warehouse_Setup", 
            "PREPARE_RECEPTION", 
            ["ALLOCATE_SPACE", "GEN_LABEL"], 
            is_warehouse_ready, 
            sop="Handle incoming procurement delivery notifications. Call the Prepare the Reception."
        )
    ]
}

log_ops = {
    "ALLOCATE_SPACE": Operator("ALLOCATE_SHELF_SPACE", cap_inv),
    "GEN_LABEL": Operator("GENERATE_INBOUND_LABEL", cap_inv)
}

# --- 4. INITIALIZATION & EXECUTION ---

# Create Agent Instances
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

# Assemble the Crew
my_crew = AgentCrew()
my_crew.add_agent(agent_stock)
my_crew.add_agent(agent_proc)
my_crew.add_agent(agent_log)

# # Subscribe STOCK_BOT to monitor inventory changes
agent_stock.observer.subscriptions = {"item_sku_101": ("MONITOR_STOCK", 1)}

# print("--- SUPPLY CHAIN MAS INITIALIZED ---")