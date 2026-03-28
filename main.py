from fastapi import FastAPI
from Agent.Core.HTN_Elements import Capability, Operator, Method
from Agent.Agent_Entity import LocalKnowledgeBase, Agent

app = FastAPI()

# This is a testing endpoint
@app.get("/")
def health_check():
    return "MAS Workflow Construction is Running"

# --- 1. Define Capability Functions ---
def check_inventory(agent, context):
    print(f"Agent {agent.ID}: Checking warehouse stock...")
    return True

def process_payment(agent, context):
    print(f"Agent {agent.ID}: Securing funds from Gateway...")
    return True

def ship_package(agent, context):
    print(f"Agent {agent.ID}: Generating tracking number...")
    return True

# --- 2. Create Capability Objects ---
cap_inventory = Capability("InventoryCheck", check_inventory, "WAREHOUSE")
cap_payment = Capability("PaymentProcess", process_payment, "FINANCE")
cap_shipping = Capability("ShippingDispatch", ship_package, "LOGISTICS")

# --- 3. Create Operators (Primitive Tasks) ---
# These are the leaf nodes of your HTN Graph
operators = {
    "OP_CHECK_STOCK": Operator("OP_CHECK_STOCK", cap_inventory),
    "OP_BILL_CUSTOMER": Operator("OP_BILL_CUSTOMER", cap_payment),
    "OP_SHIP_ITEM": Operator("OP_SHIP_ITEM", cap_shipping)
}

# --- 4. Create Methods (Compound Tasks / Logic) ---
# This defines HOW the agent thinks
methods = {
    "ORDER_FULFILLMENT": [
        Method(
            name="StandardFulfillment",
            target_task="ORDER_FULFILLMENT",
            subtasks=["OP_CHECK_STOCK", "OP_BILL_CUSTOMER", "OP_SHIP_ITEM"],
            # Logic: Only run this if LKB status is 'READY'
            constraint_fn=lambda lkb: lkb.get_status() == "READY"
        )
    ]
}

# Initialize Local Knowledge Base
my_lkb = LocalKnowledgeBase(status="READY")

# Instantiate Agent with the E-commerce Domain
my_agent = Agent(
    ID="Store_Bot_01", 
    lkb=my_lkb, 
    methods=methods, 
    operators=operators
)

@app.get("/plan")
def get_plan():
    my_plan = my_agent.run_planner("ORDER_FULFILLMENT")
    return my_plan