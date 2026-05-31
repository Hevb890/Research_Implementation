from google import genai
from google.genai import types
from typing import Dict, List, Optional
from Agent.Modules.Task_Vector_Store import registry
import datetime
import json
import time

class CommunicationModule:
    def __init__(self, api_key, model_id):
        """
        Initializes the Gemini client. No local models needed.
        """
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id
        self.threads: Dict[tuple, List[dict]] = {}
        self.negotation_count = {}

        self.agent_objectives = {}
        self.tool_schemas = {}
        self._compound_schemas = {}
        self._primitive_schemas = {}

    def set_agent_context(self, objective: dict, tool_schemas: list, compound_schemas: list=None):
        self.agent_objective = objective
        self._primitive_schemas = {
            s["name"]: s for s in (tool_schemas or []) if s.get("name")
        }
        self._compound_schemas = {
            s["name"]: s for s in (compound_schemas or []) if s.get("name")
        }

        merged = {**self._primitive_schemas, **self._compound_schemas}
        self.tool_schemas = list(merged.values())

    def update_counter(self, thread_id):
        self.negotation_count[thread_id] = self.negotation_count.get(thread_id, 0) + 1
        return self.negotation_count[thread_id]

    def _get_thread_key(self, sender:str, reciever: str) -> tuple:
        return tuple(sorted([sender, reciever]))
    

    def build_situation_message(self,sender_id: str, reciever_id: str, performative: str, lkb_state: dict, need: str) -> dict:
        thread_key = self._get_thread_key(sender_id, reciever_id)
        current_round = self.update_counter(thread_key)
        history = self.threads.get(thread_key, [])

        shareable_context = {
            k: v for k, v in lkb_state.items()
            if not any(k.startswith(p) for p in
                       ["acl:", "_failed", "_error", "current_high_level"])
        }

        situation = {
            "initiating_agent": sender_id,
            "objective_summary": self.agent_objective.get("goal_summary", ""),
            "context":           shareable_context,
            "need":              need,
            "performative":      performative,
            "round":             current_round,
            "constraints":       self.agent_objective.get("constraints", {}),
        }

        nl_text = self._generate_nl_wrapper(
            sender_id, reciever_id, situation, history
        )
 
        message_packet = {
            "sender":      sender_id,
            "receiver":    reciever_id,
            "performative":performative,
            "situation":   situation,       
            "text":        nl_text,         
            "timestamp":   datetime.datetime.now().isoformat(),
        }
 
        if thread_key not in self.threads:
            self.threads[thread_key] = []
        self.threads[thread_key].append(message_packet)
 
        return message_packet
    
    def _generate_nl_wrapper(self, sender_id, receiver_id, situation, history) -> str:
        recent = history[-2:] if history else []
        prompt = (
            f"You are {sender_id} communicating with {receiver_id}.\n"
            f"Describe this situation professionally in 2-3 sentences:\n"
            f"{json.dumps(situation, indent=2)}\n"
            f"Recent exchanges: {recent}\n"
            f"Do NOT mention internal task IDs or system names. "
            f"Speak as a business agent describing your need."
        )

        try:
            response = self.client.models.generate_content(
                model = self.model_id,
                contents = prompt,
                config = types.GenerateContentConfig(max_output_tokens=150)
            )
            return response.text.strip()
        except Exception:
            return f"{sender_id} → {receiver_id}: {situation['need']}"
        
    def evaluate_situation_with_tools(self, receiver_id: str, incoming_packet: dict, local_lkb: dict) -> dict:
        sender_id  = incoming_packet.get("sender", "UNKNOWN")
        situation  = incoming_packet.get("situation", {})
        thread_key = self._get_thread_key(sender_id, receiver_id)
        history    = self.threads.get(thread_key, [])
        round_num  = self.negotation_count.get(thread_key, 0)

        all_declerations = self._build_function_declarations(round_num)
        gemini_tools = types.Tool(function_declarations=all_declerations)

        system_prompt = self._build_objective_system_prompt(
            receiver_id, local_lkb, round_num
        )


        user_message = (
            f"You have received this situation from {sender_id}:\n\n"
            f"{json.dumps(situation, indent=2)}\n\n"
            f"Conversation history (last 3):\n"
            f"{self._format_history(history[-3:])}\n\n"
            f"Based on your objective and the situation above, decide:\n"
            f"1. If you can satisfy this need, call the appropriate tool.\n"
            f"2. If you need to negotiate terms first, call counter_proposal.\n"
            f"3. If this conflicts with your objective constraints, call reject.\n"
            f"Do NOT mention internal system task IDs in your reasoning."
        )

        for attempt in range(3):
            try:
                config = types.GenerateContentConfig(
                    system_instruction = system_prompt,
                    tools              = [gemini_tools],
                    tool_config        = types.ToolConfig(
                        function_calling_config =
                            types.FunctionCallingConfig(
                                mode = "ANY"  
                            )
                    ),
                )
                response = self.client.models.generate_content(
                    model    = self.model_id,
                    contents = user_message,
                    config   = config,
                )
 
                return self._parse_gemini_function_call(
                    response, receiver_id, sender_id, thread_key
                )
            except Exception as e:
                if "503" in str(e) and attempt < 2:
                    time.sleep(6)
                    continue
                return {
                    "decision":        "REJECT",
                    "reason":          f"Communication error: {e}",
                    "htn_task_id":     None,
                    "counter_proposal":None,
                    "tool_call_args":  None,
                }
    

    def _parse_gemini_function_call(self, response, receiver_id, sender_id, thread_key) -> dict:
        try:
            parts = response.candidates[0].contents.parts
        except (AttributeError, IndexError):
            return {
                "decision":        "REJECT",
                "reason":          "No response candidates returned",
                "htn_task_id":     None,
                "task_level":      None,
                "counter_proposal":None,
                "tool_call_args":  None,
            }
        
        fn_call = None
        for part in parts:
            if hasattr(part, "function_call") and part.function_call:
                fn_call = part.function_call
                break
        

        if fn_call is None:
            text = ""
            for part in parts:
                if hasattr(part, "text") and part.text:
                    text = part.text
                    break
            self._log_thread(thread_key, receiver_id, sender_id,
                             "NO_FUNCTION_CALL", text)
            return {
                "decision":        "REJECT",
                "reason":          text or "No function call returned",
                "htn_task_id":     None,
                "task_level":      None,
                "counter_proposal":None,
                "tool_call_args":  None,
            }
        
        tool_name = fn_call.name
        try:
            args = dict(fn_call.args) if fn_call.args else {}
        except Exception:
            args = {}

        if tool_name == "counter_proposal":
            self._log_thread(thread_key, receiver_id, sender_id,
                             "COUNTER", f"Counter: {args}")
            return {
                "decision":        "COUNTER",
                "reason":          args.get("reason", "Negotiation required"),
                "htn_task_id":     None,
                "task_level":      None,
                "counter_proposal":args,
                "tool_call_args":  args,
            }
 
        if tool_name == "reject":
            self._log_thread(thread_key, receiver_id, sender_id,
                             "REJECT", args.get("reason", "Rejected"))
            return {
                "decision":        "REJECT",
                "reason":          args.get("reason", "Request rejected"),
                "htn_task_id":     None,
                "task_level":      None,
                "counter_proposal":None,
                "tool_call_args":  args,
            }
        
        task_id, task_level = self._resolve_task_id(tool_name)
        self._log_thread(
            thread_key, receiver_id, sender_id,
            "EXECUTE",
            f"Gemini called '{tool_name}' → task={task_id} [{task_level}] "
            f"args={args}"
        )
        return {
            "decision":        "EXECUTE",
            "reason":          (
                f"Situation aligns with objective — "
                f"Gemini selected '{tool_name}' [{task_level}]"
            ),
            "htn_task_id":     task_id,
            "task_level":      task_level,
            "counter_proposal":None,
            "tool_call_args":  args,
        }
 
 
    def _build_function_declarations(self, round_num: int) -> list:
        declarations = []
 
        for schema in self.tool_schemas:
            if not schema or not schema.get("name"):
                continue
            try:
                fd = types.FunctionDeclaration(
                    name                   = schema["name"],
                    description            = schema.get("description", ""),
                    parameters_json_schema = schema.get("parameters", {}),
                )
                declarations.append(fd)
            except Exception:
                continue
 
        declarations.append(self._counter_declaration(round_num))
        declarations.append(self._reject_declaration())
        return declarations
 
    def _counter_declaration(self, round_num: int) -> types.FunctionDeclaration:
        counter_desc = (
            "Use when you can partially address the situation but need "
            "different terms — different price, quantity, timeline, or "
            "conditions. Do not use if you intend to fully execute or reject."
        )
        if round_num >= 3:
            counter_desc = (
                "DISABLED — round 3+ reached. "
                "Use 'reject' if terms are unacceptable. "
                "Do NOT call this function."
            )
        return types.FunctionDeclaration(
            name                   = "counter_proposal",
            description            = counter_desc,
            parameters_json_schema = {
                "type": "object",
                "properties": {
                    "reason":               {"type": "string",
                                             "description": "Why you are countering"},
                    "proposed_price":       {"type": "number",
                                             "description": "Counter price if applicable"},
                    "proposed_terms":       {"type": "string",
                                             "description": "Alternative terms you propose"},
                    "constraints_violated": {"type": "string",
                                             "description": "Which objective constraints were violated"},
                },
                "required": ["reason"],
            },
        )
 
    def _reject_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name                   = "reject",
            description            = (
                "Use when the situation fundamentally conflicts with your "
                "objective constraints and no counter-proposal is possible."
            ),
            parameters_json_schema = {
                "type": "object",
                "properties": {
                    "reason": {"type": "string",
                               "description": "Why this conflicts with your objective"},
                    "objective_constraint_violated": {
                        "type": "string",
                        "description": "The specific constraint that makes this impossible"
                    },
                },
                "required": ["reason"],
            },
        )
    def _build_objective_system_prompt(
        self, agent_id: str, lkb: dict, round_num: int
    ) -> str:
        obj = self.agent_objective
        clean_lkb = {
            k: v for k, v in lkb.items()
            if not str(k).startswith("acl:")
        }
        round_note = (
            "\nCRITICAL: Round 3+ — you may only EXECUTE or REJECT. "
            "Do NOT call counter_proposal."
            if round_num >= 3 else ""
        )
        return (
            f"You are {agent_id}, an autonomous agent in a multi-agent "
            f"supply chain system.\n\n"
            f"YOUR OBJECTIVE:\n"
            f"  Role:        {obj.get('role', 'autonomous agent')}\n"
            f"  Goal:        {obj.get('goal_summary', 'fulfil assigned tasks')}\n"
            f"  Constraints: {json.dumps(obj.get('constraints', {}))}\n"
            f"  Priorities:  {obj.get('priorities', [])}\n\n"
            f"YOUR CURRENT BELIEFS (LKB):\n"
            f"{json.dumps(clean_lkb, indent=2)}\n\n"
            f"DECISION RULES:\n"
            f"  - Call an operator tool ONLY if the situation aligns with "
            f"your objective AND your LKB constraints allow it.\n"
            f"  - Call counter_proposal if you can partially help but need "
            f"different terms.\n"
            f"  - Call reject if the situation conflicts with your objective.\n"
            f"  - Reason from your objective — never name internal HTN task "
            f"IDs."
            f"{round_note}"
        )
 
 
    def _resolve_task_id(self, tool_name: str) -> tuple:
        for name in self._compound_schemas:
            if name.lower() == tool_name.lower():
                return self._compound_schemas[name]["name"], "compound"
        for name in self._primitive_schemas:
            if name.lower() == tool_name.lower():
                return self._primitive_schemas[name]["name"], "primitive"
        return tool_name.upper(), "compound"   
 
    def _format_history(self, history: list) -> str:
        if not history:
            return "No previous exchanges."
        return "\n".join(
            f"{m.get('sender','?')} [{m.get('performative','?')}]: "
            f"{str(m.get('text',''))[:100]}"
            for m in history
        )
 
    def _log_thread(self, thread_key, sender, receiver, performative, text):
        if thread_key not in self.threads:
            self.threads[thread_key] = []
        self.threads[thread_key].append({
            "sender":      sender,
            "receiver":    receiver,
            "performative":performative,
            "text":        str(text)[:300],
            "timestamp":   datetime.datetime.now().isoformat(),
        })


    # Entry point for the sender side message generation
    def generate_message(self, sender_id, reciever_id, performative,
                         content, constraints):
       
        try:
            lkb_state = (json.loads(constraints)
                         if isinstance(constraints, str)
                         else dict(constraints))
        except Exception:
            lkb_state = {"raw": str(constraints)}
        return self.build_situation_message(
            sender_id    = sender_id,
            receiver_id  = reciever_id,
            performative = performative,
            lkb_state    = lkb_state,
            need         = content,
        )
    
    # Entry point for the receiver side message interpreting
    def interpret_incoming(self, reciever_id, incoming_message,
                           local_lkb, agent_collection=None):
        return self.evaluate_situation_with_tools(
            receiver_id     = reciever_id,
            incoming_packet = incoming_message,
            local_lkb       = local_lkb,
        )
 
 

    # def generate_message(self, sender_id: str, reciever_id: str, performative: str, content: str, constraints: str) -> dict:
    #     """
    #     Gemini-powered message generation that considers context and persona.
    #     Performatives: CFP, PROPOSE, ACCEPT, REJECT, REFUSE
    #     """
    #     thread_key = self._get_thread_key(sender_id, reciever_id)
    #     history = self.threads.get(thread_key,[])
    #     current_round = self.update_counter(thread_key)

    #     # Prompt Construction
    #     prompt = f"""
    #     Role: You are {sender_id}, an autonomous agent in a supply chain MAS.
    #     Context: You are talking to {reciever_id}.
    #     Current Constraints: {constraints}
    #     Performative (Intent): {performative}
    #     Core Content: {content}
        
    #     Previous Conversation:
    #     {history[-3:] if history else "No previous history."}

    #     Task:
    #     Generate a professional, autonomous natural language message. 
    #     If this is a 'PROPOSE', explain WHY you are offering these terms based on your constraints.
    #     If this is an 'ACCEPT', confirm the final parameters.
    #     """
    #     if current_round >= 3:
    #         enforcement_instruction = """
    #         CRITICAL: This is the 3rd and FINAL round of negotiation. 
    #         You are no longer allowed to use the 'NEGOTIATING' decision.
    #         If the current terms are unacceptable or missing mandatory requirements 
    #         (like transportation), you MUST return 'REJECT'.
    #         """
    #     else:
    #         enforcement_instruction = "You are in negotiation round {current_round}. Aim for alignment."

     
    #     full_prompt = prompt + enforcement_instruction


    #     for attemp_generate in range(3):
    #         try:
    #             # Generate a message via Gemini
    #             response = self.client.models.generate_content(
    #                 model=self.model_id, 
    #                 contents=full_prompt
    #             )

    #             message_packet = {
    #                 "sender": sender_id,
    #                 "reciever": reciever_id,
    #                 "performative": performative,
    #                 "text": response.text.strip(),
    #                 "timestamp": datetime.datetime.now().isoformat()
    #             }
                
    #             if thread_key not in self.threads:
    #                 self.threads[thread_key] = []
    #             self.threads[thread_key].append(message_packet)

    #             return message_packet
    #         except Exception as e:
    #             if "503" in str(e) and attemp_generate < 2:
    #                 time.sleep(6)
    #                 continue
    #             raise e

    # def interpret_incoming(self, reciever_id: str, incoming_message:dict, local_lkb: dict, agent_collection):
    #     """
    #     The 'Intention Capture' phase. The receiver uses Gemini to decide 
    #     whether to accept, counter, or trigger an HTN task.
    #     """

    #     # History Management
    #     sender_id = incoming_message['sender']
    #     thread_key = self._get_thread_key(sender_id, reciever_id)
    #     history = self.threads.get(thread_key, [])

    #     formatted_history = "\n".join([
    #         f"{msg['sender']}: {msg['text']} ({msg['performative']})" 
    #         for msg in history[-5:]
    #     ])

    #     # RAG Search and Formatting the result
    #     query_text = incoming_message['text']
    #     search_results = agent_collection.query(query_texts=[query_text], n_results=3)
    #     task_catalog = ""
    #     metadatas = search_results.get('metadatas', [[]])[0]
    #     documents = search_results.get('documents', [[]])[0]
        
    #     for i in range(len(documents)):
    #         t_id = metadatas[i].get('task_id', 'Unknown') 
    #         t_desc = documents[i]
    #         task_catalog += f"- HTN_TASK_ID: {t_id} | Description: {t_desc}\n"
        
    #     # This prompt asks Gemini to act as the Decision Maker
    #     decision_prompt = f"""
    #     Role: You are {reciever_id}, deciding how to respond to an incoming message.
    #     Conversation History With {sender_id}: {formatted_history if formatted_history else "No Previous Messages"}
    #     Local Knowledge (LKB): {json.dumps(local_lkb)}
        
    #     Incoming Message: "{query_text}"
    #     Performative: {incoming_message['performative']}

    #     AVAILABLE HTN TASK IDS (Retrieved from your Task Registry):
    #     {task_catalog if task_catalog else "No specific tasks found. Consider REJECT or COUNTER."}

    #     Your Task:
    #     1. Determine if the sender's request matches one of your HTN_TASK_IDs.
    #     2. If it matches and LKB constraints allow, choose 'EXECUTE'.
    #     3. If you need to negotiate terms first, choose 'COUNTER'.
    #     4. If the request is impossible or outside your capabilities, choose 'REJECT'.
        
    #     Return ONLY a JSON object:
    #     {{
    #         "decision": "EXECUTE" | "COUNTER" | "REJECT",
    #         "reason": "explanation of your logic",
    #         "htn_task_id": "The EXACT HTN_TASK_ID from the list above if EXECUTE, else null",
    #         "counter_proposal": "New terms/constraints if COUNTER, else null"
    #     }}
    #     """

    #     for attempt in range(3):
    #         try:
    #             response = self.client.models.generate_content(
    #                 model=self.model_id,
    #                 contents=decision_prompt,
    #                 config={'response_mime_type': 'application/json'}
    #             )
                
    #             decision_data = json.loads(response.text)
                
    #             if thread_key not in self.threads:
    #                 self.threads[thread_key] = []
    #             self.threads[thread_key].append({
    #                 "sender": reciever_id,
    #                 "reciever": sender_id,
    #                 "performative": "INTERNAL_DECISION",
    #                 "text": f"Decided to {decision_data['decision']} because {decision_data['reason']}",
    #                 "timestamp": datetime.datetime.now().isoformat()
    #             })
                
    #             return decision_data
    #         except Exception as e:
    #             # Debugging
    #             print(f"Error = {e}")
    #             if "503" in str(e) and attempt < 2:
    #                 time.sleep(6)
    #                 continue
    #             raise e