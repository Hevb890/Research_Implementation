from Agent.Core.Universal_Solver import HTNSolver
from Agent.Core.Triggering_Module import TriggeringModule
from Agent.Core.Observer_Module import Observer
from Agent.Modules.Communication_Module import  CommunicationModule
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

        # Each agent has its own independent LLM instance
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id

        # Local conversation history
        self.inbox = []
        self.outbox = {}

        # Initialize the HTN Solver with this agent's logic
        self.planner = HTNSolver(methods, operators, lkb)
        self.trigger = TriggeringModule(self.planner, self)
        self.observer = Observer(self.ID, self.trigger)
        self.comm_module = CommunicationModule(api_key, model_id)

    def speak(self, recipient_id, message_context):
        """Internal LLM Capability: Generates a message for another agent."""
        prompt = f"Agent {self.ID} to {recipient_id}: {message_context}"
        response = self.client.models.generate_content(model=self.model_id, contents=prompt)
        return response.text
    
    def execute_plan(self, plan):
        """Action Phase: Iterates through the HTN Plan."""
        for task in plan:
            if "TALK" in task.task_id:
                target = task.params.get("target_agent")
                msg = self.speak(target, self.lkb.get_status())
                print(f"[{self.ID} Sent to {target}]: {msg}")
            else:
                task.capability.invoke(self, self.lkb)



    