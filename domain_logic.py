# import time
import os
from Agent.Modules.Communication_Module import CommunicationModule 
from Agent.Core.HTN_Elements import Capability, Method, Operator
from Agent.Agent_Entity import Agent
# from Agent.Core.Trace_Logger import global_trace
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase
from Agent.Agent_Crew import AgentCrew
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
model_id = os.getenv("GEMINI_MODEL_ID")

# --- 1. LOCAL BRAIN SETUP ---
# Initialize the local brain once to save memory
local_comm = CommunicationModule(api_key, model_id)

# --- 2. AGENT 01: FRAUD BOT ---
# LKB: Starting with has_phone as None to force communication
lkb_01 = LocalKnowledgeBase("FRAUD_BOT_01", {
    "fraud_score": 90, 
    "user_status": "Standard",
    "has_phone": None 
})

# Capabilities
cap_comm = Capability("CommModule", lambda a, c, **k: True, "LocalBrain")
cap_db = Capability("UserDatabase", lambda a, c, **k: True, "AuthModule")

# Operators
test_operators_01 = {
    "VOID_TRANSACTION": Operator("VOID_TRANSACTION", cap_db),
    "SUSPEND_ACCOUNT": Operator("SUSPEND_ACCOUNT", cap_db),
    "SEND_SMS": Operator("SEND_SMS", cap_db), # ADD THIS
    "REQUEST_USER_DATA": Operator("TALK:REQUEST:has_phone", cap_comm, {"target_agent": "DATA_BOT_02"})
}

# Methods (Simplified for clarity)
test_methods_01 = {
    "HANDLE_FRAUD": [
        Method(
            "Critical_Response", 
            "HANDLE_FRAUD", 
            ["VOID_TRANSACTION", "NOTIFY_USER"], 
            lambda lkb: lkb.get_param("fraud_score") > 80,
            sop="High-level fraud mitigation protocol involving transaction termination and user alerting."
        )
    ],
    "NOTIFY_USER": [
        Method(
            "Delegate_Query", 
            "NOTIFY_USER", 
            ["REQUEST_USER_DATA"], 
            lambda lkb: lkb.get_param("has_phone") is None,
            sop="Protocol to request external contact data when internal records are missing."
        )
    ]
}

agent_01 = Agent(
    ID="FRAUD_BOT_01",
    comm_module=local_comm,
    lkb=lkb_01,
    methods=test_methods_01,
    operators=test_operators_01,
    trigger_func=lambda var, val: var == "fraud_score" and val > 50
)

agent_01.observer.subscriptions = {
    "fraud_score": ("HANDLE_FRAUD", 1) 
}

# --- 3. AGENT 02: DATA BOT ---
lkb_02 = LocalKnowledgeBase("DATA_BOT_02", {"user_101_phone": True})

data_operators = {
    "NOTIFY_DELAY": Operator("NOTIFY_DELAY", cap_db),
    "HANDLE_RETURN": Operator("HANDLE_RETURN", cap_db) 
}

data_methods = {
    "has_phone": [
        Method(
            "DB_Query", 
            "has_phone", 
            ["HANDLE_RETURN"], 
            lambda lkb: True,
            sop="A secure database lookup task to verify if a valid phone number exists for the current user."
        )
    ]
}

agent_02 = Agent(
    ID="DATA_BOT_02",
    comm_module=local_comm,
    lkb=lkb_02,
    methods=data_methods,
    operators=data_operators,
    trigger_func=lambda v, val: False
)

# --- 4. EXECUTION ---
my_crew = AgentCrew()
my_crew.add_agent(agent_01)
my_crew.add_agent(agent_02)

# print("--- STARTING LOCAL MAS SIMULATION ---")
# # Trigger the fraud event
# agent_01.observer.on_update_received("fraud_score", 95)

# # Give the local models time to process (Phi-3 is slower than BERT)
# time.sleep(5)

# # --- 5. LOG ANALYSIS ---
# def print_logs(agent_id):
#     print(f"\n--- {agent_id} ACTIVITY ---")
#     for entry in global_trace.get_agent_logs(agent_id):
#         print(f"[{entry['timestamp']}] {entry['text']}")

# print_logs("FRAUD_BOT_01")

# time.sleep(10)
# print_logs("DATA_BOT_02")