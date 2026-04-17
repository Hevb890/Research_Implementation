from Agent.Core.Universal_Solver import HTNSolver
from Agent.Core.Triggering_Module import TriggeringModule
from Agent.Core.Observer_Module import Observer
from Agent.Core.Trace_Logger import global_trace
from google import genai
from Agent.Modules.Task_Vector_Store import registry

class Agent:
    def __init__(self, ID, lkb, methods, operators, trigger_func, comm_module):
        self.ID = ID
        self.lkb = lkb
        self.crew = None

        # Initialize the HTN Solver with this agent's logic
        self.planner = HTNSolver(methods, operators, lkb, self.ID, self)
        self.trigger = TriggeringModule(self.planner, self)
        self.observer = Observer(self.ID, self.trigger, self.lkb, trigger_func)
        self.comm_module = comm_module

        self.current_high_level_task = None
        self.is_waiting = False
        
        # Decentralized Knowledge Repo: Initialized once per agent
        self.collection = registry.initialize_agent_repo(self)

    def speak(self, recipient_id, task_intent):
        """
        SENDER SIDE: 
        Uses Gemini + RAG to wrap a Task ID into a professional NL message.
        """
        # 1. Generate RAG-based message using this agent's private collection
        # We pass 'self' so the comm_module can access self.collection
        msg_package = self.comm_module.generate_message(self, recipient_id, task_intent)
        
        # 2. Logic for State Management (Wait-States for remote requests)
        # If the task intent indicates a request for data/action from another agent
        if "REQUEST" in task_intent or "TALK" in task_intent:
            # Extract the specific parameter we are waiting for
            param_name = task_intent.split(":")[-1] if ":" in task_intent else "remote_response"
            
            # Use a correlation ID if your comm_module provides one, else use task name
            corr_id = msg_package.get("intent", task_intent)
            self.lkb.set_pending(corr_id, param_name)
            self.is_waiting = True
            
            global_trace.add_log(self.ID, f"Sent request to {recipient_id}. Entering WAIT state for {param_name}.")
        
        return msg_package.get("full_message", "PROTOCOL_ERROR")

    def accept_remote_planning(self, sender_id, nl_message, bridge_node_id):
        """
        RECEIVER SIDE:
        Uses Vector Search + Gemini to decode NL back into an internal Task ID.
        """
        # 1. Interpret NL into a Task ID using this agent's collection
        # Pass 'self' to allow semantic search against decentralized repo
        interpretation = self.comm_module.interpret_incoming(self, nl_message)
        
        target_task = interpretation.get("task_id")
        confidence = interpretation.get("confidence", 0)

        if target_task and confidence > 0:
            global_trace.add_log(self.ID, f"Interpreted message from {sender_id} as Task: {target_task}")
            
            # 2. Stitch the local plan onto the global coordination graph
            # This triggers the HTN Solver to find a method for the interpreted task
            self.planner.plan([target_task], parent_node_id=bridge_node_id)
            
            return True
        else:
            global_trace.add_log(self.ID, f"FAILED to interpret message from {sender_id}: '{nl_message}'")
            return False