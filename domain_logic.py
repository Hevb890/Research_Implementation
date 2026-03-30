from Agent.Core.HTN_Elements import Method, Capability, Operator

# --- Logic Functions ---
def talk_logic(agent, lkb, **kwargs):
    # This triggers the Crew.dispatch_message inside Agent_Entity
    return True 

def update_sys(agent, lkb, **kwargs):
    print(f"[{agent.ID}] System Update: Success")
    return True

# --- Operators ---
OPS = {
    "OP_TALK_TO_WAREHOUSE": Operator("OP_TALK_TO_WAREHOUSE", Capability("Comm", talk_logic, "LLM"), {"target_agent": "Warehouse_Bot"}),
    "OP_TALK_TO_SALES": Operator("OP_TALK_TO_SALES", Capability("Comm", talk_logic, "LLM"), {"target_agent": "Sales_Bot"}),
    "OP_RESERVE_STOCK": Operator("OP_RESERVE_STOCK", Capability("Inventory", update_sys, "SQL"))
}

# --- Methods ---
METHODS = {
    "HANDLE_OUT_OF_STOCK": [
        Method(
            name="Request_Restock",
            target_task="HANDLE_OUT_OF_STOCK",
            subtasks=["OP_TALK_TO_WAREHOUSE"],
            constraint_fn=lambda lkb: lkb.get_param("inventory") <= 0
        )
    ],
    "PROCESS_COORDINATION": [
        Method(
            name="Confirm_Shipment",
            target_task="PROCESS_COORDINATION",
            subtasks=["OP_RESERVE_STOCK", "OP_TALK_TO_SALES"],
            constraint_fn=lambda lkb: True
        )
    ]
}