from Agent.Core.HTN_Elements import Method, Capability, Operator

# Capabilities
def talk_logic(agent, lkb):
    return True

def update_sys(agent, lkb):
    print(f"[{agent.ID}] Updating ERP System...")

# Operators
OPS = {
    "OP_TALK_TO_WAREHOUSE": Operator("OP_TALK_TO_WAREHOUSE", Capability("Comm", talk_logic, "LLM"), {"target_agent": "Warehouse_Bot"}),
    "OP_TALK_TO_SALES": Operator("OP_TALK_TO_SALES", Capability("Comm", talk_logic, "LLM"), {"target_agent": "Sales_Bot"}),
    "OP_PROCESS_REFUND": Operator("OP_PROCESS_REFUND", Capability("Finance", update_sys, "Stripe")),
    "OP_RESERVE_STOCK": Operator("OP_RESERVE_STOCK", Capability("Inventory", update_sys, "SQL"))
}

# Methods
METHODS = {
    "HANDLE_ORDER": [
        Method("Process_Standard", "HANDLE_ORDER", ["OP_RESERVE_STOCK"], 
               lambda lkb: lkb.get_param("stock") > 0),
        Method("Out_Of_Stock", "HANDLE_ORDER", ["OP_TALK_TO_WAREHOUSE"], 
               lambda lkb: lkb.get_param("stock") <= 0)
    ],
    "PROCESS_INCOMING_MESSAGE": [
        Method("Confirm_Restock", "PROCESS_INCOMING_MESSAGE", ["OP_TALK_TO_SALES"], 
               lambda lkb: True) 
    ]
}