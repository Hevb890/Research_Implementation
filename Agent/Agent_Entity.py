from Agent.Core.Universal_Solver import HTNSolver
from Agent.Core.Triggering_Module import TriggeringModule
from Agent.Core.Observer_Module import Observer
from Agent.Core.Trace_Logger import global_trace
from google import genai


    
class Agent:
    def __init__(self, ID, lkb, methods, operators, trigger_func, comm_module):
        self.ID = ID
        self.lkb = lkb
        self.crew = None

        # Local conversation history
        # self.inbox = []
        # self.outbox = {}

        # Initialize the HTN Solver with this agent's logic
        self.planner = HTNSolver(methods, operators, lkb, self.ID, self)
        self.trigger = TriggeringModule(self.planner, self)
        self.observer = Observer(self.ID, self.trigger, self.lkb, trigger_func)
        self.comm_module = comm_module

        self.current_high_level_task = None
        self.is_waiting = False

    

    def speak(self, reciepint_id, task_intent):
        """
        Interacts with CommModule to generate a message.
        If the intent is a REQUEST, it manages the LKB Wait-State.
        """
        context = self.lkb.get_status()
        msg_package = self.comm_module.generate_message(reciepint_id, context, self.ID, task_intent)
        if msg_package.get("corr_id"):
            param_name = task_intent.split(":")[-1] if ":" in task_intent else "external_data"
            self.lkb.set_pending(msg_package["corr_id"], param_name)
            self.is_waiting = True
        
        return msg_package.get("full_message", "PROTOCOL_ERROR")
    

    def accept_remote_planning(self, sender_id, nl_message, bridge_node_id):
            """
            The entry point for Phase 1 (Planning).
            Converts NL into a Task and stitches it into the Global Graph.
            """
            # 1. Interpret NL into a Task ID via LLM
            context = self.lkb.get_status()
            interpretation = self.comm_module.interpret_incoming(self.ID, context, nl_message)
            target_task = interpretation.get("task_id")
            print(target_task)
            if target_task:
                global_trace.add_log(self.ID, f"Planning for interpreted task: {target_task}")
                
                # 2. Trigger the local solver. 
                # This 'stitches' Agent B's tree onto Agent A's bridge_node_id.
                self.planner.plan([target_task], parent_node_id=bridge_node_id)