from Agent.Core.Universal_Solver import HTNSolver
from Agent.Core.Triggering_Module import TriggeringModule
from Agent.Core.Observer_Module import Observer
from Agent.Core.Trace_Logger import global_trace
from Agent.Modules.Task_Vector_Store import registry

class Agent:
    def __init__(self, ID, lkb, methods, operators, trigger_func, comm_module, propagator=None, learner=None):
        self.ID = ID
        self.lkb = lkb
        self.crew = None

        # Initialize the HTN Solver with this agent's logic
        self.planner = HTNSolver(methods, operators, lkb, self.ID, self, propagator, learner)
        self.trigger = TriggeringModule(self.planner, self)
        self.observer = Observer(self.ID, self.trigger, self.lkb, trigger_func)
        self.comm_module = comm_module

        self.current_high_level_task = None
        self.is_waiting = False
        
        # Decentralized Knowledge Repo: Initialized once per agent
        self.collection = registry.initialize_agent_repo(self)

    async def speak(self, recipient_id, content, performative="CFP", parent_trace_id=None):
        """
        SENDER SIDE: 
        Initiates or Continues a negotation dialogue
        """
        my_knowledge = self.lkb.get_all()

        message_packet = self.comm_module.generate_message(
            sender_id = self.ID,
            reciever_id = recipient_id,
            performative = performative,
            content = content,
            constraints = str(my_knowledge)
        )

        if performative in ["CFP", "PROPOSE"]:
            self.is_waiting = True
        else:
            self.is_waiting = False

        if self.crew:
            return await self.crew.relay_planning_request(self.ID, recipient_id, message_packet, parent_trace_id=parent_trace_id)
        return message_packet

    async def accept_remote_planning(self, incoming_packet: dict, parent_trace_id=None):
        """
        Handle Autonomous Decision Making and Negotiation
        """

        # print(f"[{self.ID}] Recieved {incoming_packet['performative']} from {incoming_packet['sender']}")
        global_trace.add_log(self.ID, f"Recieved {incoming_packet['performative']} from {incoming_packet['sender']}")
        
        # Ask Gemini to interpret and decide
        decision_data = self.comm_module.interpret_incoming(
            reciever_id = self.ID,
            incoming_message = incoming_packet,
            local_lkb = self.lkb.get_all(), # Current local knowledge about world
            agent_collection = self.collection
        )

        decision = decision_data.get("decision")
        reason = decision_data.get("reason")

        if decision == "EXECUTE":
            task_id = decision_data.get("htn_task_id")

            if self.current_high_level_task == task_id:
                global_trace.add_log(self.ID, f"RECURSION PREVENTED: Task {task_id} already in progress.")
                return {"status": "IN_PROGRESS", "reason": "Task already executing."}

            self.current_high_level_task = task_id
            global_trace.add_log(self.ID, f"Decision: ACCEPTED. Reason: {reason}. Starting Task: {task_id}")
            
            execution_result = await self.trigger._activate([task_id], parent_node_id=parent_trace_id, replan_depth=0)

            self.current_high_level_task = None

            top_level_failure_key = f"{task_id}_failed"
            if self.lkb.get_param(top_level_failure_key):
                return {
                    "decision": "EXECUTE",
                    "status":   "FAILED",
                    "reason":   f"Execution failed: {self.lkb.get_param(top_level_failure_key)}"
                }
 
            return {
                "decision":     "EXECUTE",
                "status":       "COMPLETED",
                "reason":       reason,
                "returned_data": self.lkb.get_all()
            }
        
        elif decision == "COUNTER":
            counter_items = decision_data.get("counter_proposal")
            # print(f"[{self.ID}] Decision: NEGOTIATING. Reason: {reason}")
            global_trace.add_log(self.ID, f"Decision: NEGOTIATING. Reason: {reason}")

            return await self.speak(
                recipient_id=incoming_packet['sender'],
                content = counter_items,
                performative = "PROPOSE",
                parent_trace_id=parent_trace_id
            )
        
        elif decision == "REJECT":
            # print(f"[{self.ID}] Decision: REJECTED. Reason: {reason}")
            global_trace.add_log(self.ID, f"Decision: REJECTED. Reason: {reason}")
            self.current_high_level_task = None
            return {"status": "rejected", "reason": reason}