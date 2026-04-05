from Agent.Core.HTN_Elements import Capability, Method, Operator
from Agent.Agent_Entity import Agent
from Agent.Core.Trace_Logger import global_trace
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase

my_lkb = LocalKnowledgeBase("FRAUD_BOT_01", {
    "fraud_score": 90, 
    "user_status": "Standard", 
    "has_phone": True
})

# --- Capabilities ---
cap_payment = Capability("PaymentGateway", lambda a, c, **k: True, "StripModule")
cap_notify = Capability("NotificationService", lambda a, c, **k: True, "TwilioModule")
cap_db = Capability("UserDatabase", lambda a, c, **k: True, "AuthModule")

# --- Operators ---
test_operators = {
    "VOID_TRANSACTION": Operator("VOID_TRANSACTION", cap_payment),
    "SUSPEND_ACCOUNT": Operator("SUSPEND_ACCOUNT", cap_db, {"level": "PERMANENT"}),
    "FLAG_FOR_REVIEW": Operator("FLAG_FOR_REVIEW", cap_db, {"level": "TEMPORARY"}),
    "SEND_SMS_CHALLENGE": Operator("SEND_SMS_CHALLENGE", cap_notify, {"template": "FRUAD_SMS"}),
    "SEND_EMAIL_ALERT": Operator("SEND_EMAIL_ALERT", cap_notify, {"template": "SECURITY_EMAIL"})
}

test_methods = {
    # Level 1: The entry point triggered by the Observer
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
            name="Total_Lockdown",
            target_task="SECURE_ACCOUNT",
            subtasks=["SUSPEND_ACCOUNT", "SEND_EMAIL_ALERT"],
            constraint_fn=lambda lkb: lkb.get_param("user_status") != "VIP"
        ),
        Method(
            name="VIP_Phone_Verification",
            target_task="SECURE_ACCOUNT",
            subtasks=["SEND_SMS_CHALLENGE"],
            constraint_fn=lambda lkb: lkb.get_param("user_status") == "VIP"
        )
    ],
    "NOTIFY_USER": [
        Method(
            name="Contact_Mobile",
            target_task="NOTIFY_USER",
            subtasks=["SEND_SMS_CHALLENGE"],
            constraint_fn=lambda lkb: lkb.get("has_phone") == True
        ),
        Method(
            name="Contact_Email",
            target_task="NOTIFY_USER",
            subtasks=["SEND_EMAIL_ALERT"],
            constraint_fn=lambda lkb: lkb.get("has_phone") == False
        )
    ]
}

# --- Conditional Triggering Function ---
def check_fraud_threshold(var_name, value):
    if var_name == "fraud_score":
        return value > 50
    return False

# --- Agent Initialization ---
agent_01 = Agent(
    ID="FRAUD_BOT_01",
    api_key="AIzaSyBnr7kV-fJEytbALv1bkNoTETctYULbyQA",
    model_id="gemini-3-flash-preview",
    lkb=my_lkb,
    methods=test_methods,
    operators=test_operators,
    trigger_func=check_fraud_threshold
)
agent_01.observer.subscriptions = {
    "fraud_score": ("HANDLE_FRAUD_ALERT", 1) 
}

# Trigger the process (Simulating and incoming order event)
agent_01.observer.on_update_received("fraud_score", 90)

# Retrieve the logs to verify the hierarchy
logs = global_trace.get_agent_logs("FRAUD_BOT_01")
import time
time.sleep(2) 

logs = global_trace.get_agent_logs("FRAUD_BOT_01")
for entry in logs:
    print(f"[{entry['timestamp']}] {entry['text']}")