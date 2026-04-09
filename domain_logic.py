import time
import uuid
from Agent.Core.HTN_Elements import Capability, Method, Operator
from Agent.Agent_Entity import Agent
from Agent.Core.Trace_Logger import global_trace
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase
from Agent.Agent_Crew import AgentCrew
from dotenv import load_dotenv
import os
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_ID = os.getenv("GEMINI_MODEL_ID")

# --- 1. LKB Setup (Starting with missing data to force delegation) ---
my_lkb = LocalKnowledgeBase("FRAUD_BOT_01", {
    "fraud_score": 90, 
    "user_status": "Standard",
    "has_phone": None # We don't know if they have a phone yet
})

# --- 2. Capabilities ---
cap_payment = Capability("PaymentGateway", lambda a, c, **k: True, "StripModule")
cap_notify = Capability("NotificationService", lambda a, c, **k: True, "TwilioModule")
cap_db = Capability("UserDatabase", lambda a, c, **k: True, "AuthModule")
# New Communication Capability for Delegation
cap_comm = Capability("CommModule", lambda a, c, **k: True, "GeminiModule")

# --- 3. Operators ---
test_operators = {
    "VOID_TRANSACTION": Operator("VOID_TRANSACTION", cap_payment),
    "SUSPEND_ACCOUNT": Operator("SUSPEND_ACCOUNT", cap_db, {"level": "PERMANENT"}),
    "FLAG_FOR_REVIEW": Operator("FLAG_FOR_REVIEW", cap_db, {"level": "TEMPORARY"}),
    "SEND_SMS_CHALLENGE": Operator("SEND_SMS_CHALLENGE", cap_notify, {"template": "FRUAD_SMS"}),
    "SEND_EMAIL_ALERT": Operator("SEND_EMAIL_ALERT", cap_notify, {"template": "SECURITY_EMAIL"}),
    
    # NEW: Delegation Operator (Triggered when we need data from another agent)
    "REQUEST_USER_DATA": Operator("TALK:REQUEST:has_phone", cap_comm, {"target_agent": "DATA_STORE_02"})
}

# --- 4. Methods (Preserving hierarchy + adding Delegation logic) ---
test_methods = {
    "HANDLE_FRAUD_ALERT": [
        Method(
            name="Critical_Fraud_Response",
            target_task="HANDLE_FRAUD_ALERT",
            subtasks=["VOID_TRANSACTION", "SECURE_ACCOUNT"],
            constraint_fn=lambda lkb: lkb.get_param("fraud_score") > 80
        ),
        Method(
            name="Suspicious_Activity_Review",
            target_task="HANDLE_FRAUD_ALERT",
            subtasks=["FLAG_FOR_REVIEW", "NOTIFY_USER"],
            constraint_fn=lambda lkb: lkb.get_param("fraud_score") <= 80
        )
    ],
    "SECURE_ACCOUNT": [
        Method(
            name="Account_Lockdown_Flow",
            target_task="SECURE_ACCOUNT",
            subtasks=["SUSPEND_ACCOUNT", "NOTIFY_USER"], # Delegate notification after lock
            constraint_fn=lambda lkb: True
        )
    ],
    "NOTIFY_USER": [
        # Branch 1: We have the data, proceed to SMS
        Method(
            name="Contact_Mobile",
            target_task="NOTIFY_USER",
            subtasks=["SEND_SMS_CHALLENGE"],
            constraint_fn=lambda lkb: lkb.get_param("has_phone") == True
        ),
        # Branch 2: We have the data, proceed to Email
        Method(
            name="Contact_Email",
            target_task="NOTIFY_USER",
            subtasks=["SEND_EMAIL_ALERT"],
            constraint_fn=lambda lkb: lkb.get_param("has_phone") == False
        ),
        # Branch 3: DELEGATION SCENARIO - Missing data
        Method(
            name="Delegate_Data_Discovery",
            target_task="NOTIFY_USER",
            subtasks=["REQUEST_USER_DATA"],
            constraint_fn=lambda lkb: lkb.get_param("has_phone") is None
        )
    ]
}

# --- 5. Initializing Agent ---
agent_01 = Agent(
    ID="FRAUD_BOT_01",
    api_key=API_KEY, # Use env variables in production
    model_id=MODEL_ID,
    lkb=my_lkb,
    methods=test_methods,
    operators=test_operators,
    trigger_func=lambda var, val: var == "fraud_score" and val > 50
)

agent_01.observer.subscriptions = {
    "fraud_score": ("HANDLE_FRAUD_ALERT", 1) 
}

# --- Agent 02 Capbilities ---
cap_search = Capability("DatabaseSearch", lambda a, c, **k: True,  "SQLModule")

# --- Agent 02 Operators ---
data_operator = {
    "QUERY_USER_DB": Operator("QUERY_USER_DB", cap_search)
}

# --- Agent 02 Methods ---
data_methods = {
    "has_phone": [
        Method(
            name="Fetch_Contact_Details",
            target_task="has_phone",
            subtasks=["QUERY_USER_DB"],
            constraint_fn=lambda lkb: True
        )
    ]
}

my_lkb_02 = LocalKnowledgeBase("DATA_BOT_02", {"user_101_phone": True})

agent_02 = Agent(
    ID="DATA_BOT_02",
    api_key=API_KEY,
    model_id=MODEL_ID,
    lkb=my_lkb_02,
    methods=data_methods,
    operators=data_operator,
    trigger_func=lambda v, val: False
)


# --- Creating the Agent Crew
my_crew = AgentCrew()

my_crew.add_agent(agent_01)
my_crew.add_agent(agent_02)

# --- 6. Simulating Asynchronous Interaction ---

print("--- STEP 1: Incoming Fraud Alert (Missing 'has_phone' data) ---")
agent_01.observer.on_update_received("fraud_score", 90)

time.sleep(2)

# --- 7. Final Verification ---
print("\n--- EXECUTION LOGS - Fraud_BOT_01 ---")
logs = global_trace.get_agent_logs("FRAUD_BOT_01")
for entry in logs:
    print(f"[{entry['timestamp']}] {entry['text']}")

time.sleep(2)

print("\n--- EXECUTION LOGS - DATA_BOT_02 ---")
logs = global_trace.get_agent_logs("DATA_BOT_02")
for entry in logs:
    print(f"[{entry['timestamp']}] {entry['text']}")