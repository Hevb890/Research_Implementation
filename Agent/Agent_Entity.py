from Agent.Core.Universal_Solver import HTNSolver
from Agent.Core.Triggering_Module import TriggeringModule
from Agent.Core.Observer_Module import Observer
from Agent.Modules.Communication_Module import  CommunicationModule
from Agent.Core.Trace_Logger import global_trace
from google import genai

class LocalKnowledgeBase:
    def __init__(self, status):
        self.status = status
    def get_status(self):
        return self.status
    
class Agent:
    def __init__(self, ID, api_key, model_id, lkb, methods, operators):
        self.ID = ID
        self.lkb = lkb
        self.crew = None

        # Each agent has its own independent LLM instance
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id

        # Local conversation history
        self.inbox = []
        self.outbox = {}

        # Initialize the HTN Solver with this agent's logic
        self.planner = HTNSolver(methods, operators, lkb)
        self.trigger = TriggeringModule(self.planner, self)
        self.observer = Observer(self.ID, self.trigger, self.lkb)
        self.comm_module = CommunicationModule(api_key, model_id)

    def speak(self, recipient_id):
        """Internal LLM Capability: Generates a message for another agent."""
        context = self.lkb.get_status()
        return self.comm_module.generate_message(recipient_id, context, self)
    
    def execute_plan(self, plan, origin_node=None):
        """Action Phase: Iterates through the HTN Plan."""
        if not plan:
            print(f"[{self.ID}] Logic: No valid plan to execute.")
            return
        current_parent = origin_node

        global_trace.add_log(self.ID, f"Starting plan execution ({len(plan)} steps)")
        for task in plan:
            global_trace.add_log(self.ID, f"Executing Task {task.task_id}")
            node_id = global_trace.add_node(f"{self.ID}: {task.task_id}", "HTN_STEP")
            print(f"DEBUG[{self.ID}: Created Node: {node_id}]")
            global_trace.add_edge(current_parent, node_id, "then")
            if "TALK" in task.task_id or "DELEGATE" in task.task_id:
                target = task.params.get("target_agent")
                global_trace.add_log(self.ID, f"Communicating to {target}")
                msg = self.speak(target)
                msg_node = global_trace.add_node(f"Message to {target}", "COMMUNICATION")
                global_trace.add_edge(node_id, msg_node, "triggers")
                if self.crew:
                    self.crew.dispatch_message(self.ID, target, msg)
                else:
                    print(f"[Error] {self.ID} is not connected to a Crew!")
            else:
                print(f"[{self.ID}] Performing Action: {task.task_id}")
                task.capability.invoke(self, self.lkb)

            current_parent = node_id

    