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
        self.planner = HTNSolver(methods, operators, lkb, self.ID)
        self.trigger = TriggeringModule(self.planner, self)
        self.observer = Observer(self.ID, self.trigger, self.lkb, trigger_func)
        self.comm_module = comm_module

        self.current_high_level_task = None
        self.is_waiting = False

    def handle_incoming(self, sender_id, raw_message, entry_node=None):
        """
        DECENTRALIZED ENTRY POINT:
        Called by the Crew/Bus when a message is directed at this agent
        """
        global_trace.add_log(self.ID, f"Recieved message from {sender_id}")

        context = self.lkb.get_status()
        interpretation = self.comm_module.interpret_incoming(self.ID, context, raw_message)

        category = interpretation.get("category", "INFO")

        if category == "RESPONSE":
            corr_id = interpretation.get("corr_id")
            val = interpretation.get("extracted_value")
            
            if corr_id in self.lkb.pending_requests:
                target_param = self.lkb.pending_requests.pop(corr_id)
                self.lkb.update_param(target_param, val)
                global_trace.add_log(self.ID, f"Data recieved for {target_param}")

                self.is_waiting = False
                self.trigger._activate(self.current_high_level_task)

        elif category == "DELEGATION":
            new_task = interpretation.get("task_id")
            if new_task:
                global_trace.add_log(self.ID, f"Accepted delegated task: {new_task}")
                self.trigger._activate(new_task)
        else:
            global_trace.add_log(self.ID, "Message logged as INFO (No trigger)")

    def speak(self, reciepint_id, task_intent):
        """
        Interacts with CommModule to generate a message.
        If the intent is a REQUEST, it manages the LKB Wait-State.
        """
        print("Triggering Speak")
        context = self.lkb.get_status()
        msg_package = self.comm_module.generate_message(reciepint_id, context, self.ID, task_intent)
        print(msg_package)
        if msg_package.get("corr_id"):
            param_name = task_intent.split(":")[-1] if ":" in task_intent else "external_data"
            self.lkb.set_pending(msg_package["corr_id"], param_name)
            self.is_waiting = True
        
        return msg_package.get("full_message", "PROTOCOL_ERROR")
    
    def execute_plan(self, plan, origin_node=None):
        """
        Action Phase: Executes the HTN Plan step-by-step
        Will pause if a 'Wait State' is triggered by a TALK/REQUEST operator.
        """
        if not plan:
            global_trace.add_log(self.ID, "Plan is empty or completed")
            return
        current_parent = origin_node

        if not self.is_waiting:
            self.current_high_level_task = plan[0].task_id
        
        for task in plan:
            if self.is_waiting:
                global_trace.add_log(self.ID, "Execution Paused: Waiting for Correlation Response.")
                break
            # Adding Graph Construction Logic
            is_primitive = task in self.planner.operators

            node_id = global_trace.add_node(
                label=f"{self.ID}: {task}",
                node_type="Primitive" if is_primitive else "Compund"
            )

            if current_parent:
                global_trace.add_edge(current_parent, node_id, label="decomposed using method")

            global_trace.add_log(self.ID, f"Processing Task: {task.task_id}")
            
            if 'TALK' in task.task_id or 'DELEGATE' in task.task_id:
                target = task.params.get("target_agent", "BROADCAST")
                intent = task.params.get("intent", task.task_id)
                msg_content = self.speak(target, intent)
        
                msg_node = global_trace.add_node(f"Message to {target}", "COMMUNICATION")
                global_trace.add_edge(node_id, msg_node, label="sends_nl")

                if self.crew:
                    self.crew.dispatch_message(self.ID, target, msg_content)
            elif is_primitive:
                task.capability.invoke(self, self.lkb)
            
            else:
                global_trace.add_log(self.ID, f"Compund Task {task.task_id} decomposed")

            current_parent = node_id


    