from Agent.Core.Universal_Solver import HTNSolver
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

    def run_planner(self, high_level_task):
        print(f"\n--- Agent {self.ID} Planning for: {high_level_task} ---")
        plan = self.planner.plan([high_level_task])

    def speak(self, recipient_id, context_data):
        """ The private LLM capability for the agent. """
        prompt = (
            f"You are Agent {self.ID}. Target: {recipient_id}. "
            f"Context: {context_data}. Generate a short coordinate message."
        )

        response = self.client.models.generate_content(
            model = self.model_id,
            contents=prompt
        )

        if recipient_id not in self.outbox:
            self.outbox[recipient_id] = []
            self.outbox[recipient_id].append(response.text)
        
        return response.text
    
    def execute_plan(self, plan):
        if not plan:
            print(f"Agent {self.ID}: Nothing to execute.")
            return
        print(f"--- Agent {self.ID} Executing Plan ---")
        for task in plan:
            if "TALK" in task.task_id:
                recipient = task.params.get("target_agent", "Unknown")
                message = self.speak(recipient, self.lkb.get_status())
                print(f"[{self.ID}] >> MESSAGE TO [{recipient}]: {message}")
            else:
                print(f"[{self.ID}] >> PERFORMING: {task.task_id}")
                task.capability.invoke(self, self.lkb)
