from Agent.Core.Universal_Solver import HTNSolver
from Agent.Core.Base_Models import TriggeringModule, CommunicationModule, Observer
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

    def speak(self, recipient_id, context_data):
       return self.comm_module.generate_agent_message(recipient_id, context_data)


class AgentCrew:
    def __init__(self):
        self.agents = {}
    
    def add_agent(self, agent):
        """ Register an agent into the crew """
        self.agents[agent.ID] = agent
        print(f"Crew: Agent {agent.ID} has joined the group")
    
    def on_slider_move(self, param_name, new_value):
        for agent in self.agents.values():
            agent.observer.on_update_recieved(param_name, new_value)
    