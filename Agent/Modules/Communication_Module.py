from google import genai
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

    def update_counter(self, thread_id):
        self.negotation_count[thread_id] = self.negotation_count.get(thread_id, 0) + 1
        return self.negotation_count[thread_id]

    def _get_thread_key(self, sender:str, reciever: str) -> tuple:
        return tuple(sorted([sender, reciever]))

    def generate_message(self, sender_id: str, reciever_id: str, performative: str, content: str, constraints: str) -> dict:
        """
        Gemini-powered message generation that considers context and persona.
        Performatives: CFP, PROPOSE, ACCEPT, REJECT, REFUSE
        """
        thread_key = self._get_thread_key(sender_id, reciever_id)
        history = self.threads.get(thread_key,[])
        current_round = self.update_counter(thread_key)

        # Prompt Construction
        prompt = f"""
        Role: You are {sender_id}, an autonomous agent in a supply chain MAS.
        Context: You are talking to {reciever_id}.
        Current Constraints: {constraints}
        Performative (Intent): {performative}
        Core Content: {content}
        
        Previous Conversation:
        {history[-3:] if history else "No previous history."}

        Task:
        Generate a professional, autonomous natural language message. 
        If this is a 'PROPOSE', explain WHY you are offering these terms based on your constraints.
        If this is an 'ACCEPT', confirm the final parameters.
        """
        if current_round >= 3:
            enforcement_instruction = """
            CRITICAL: This is the 3rd and FINAL round of negotiation. 
            You are no longer allowed to use the 'NEGOTIATING' decision.
            If the current terms are unacceptable or missing mandatory requirements 
            (like transportation), you MUST return 'REJECT'.
            """
        else:
            enforcement_instruction = "You are in negotiation round {current_round}. Aim for alignment."

     
        full_prompt = prompt + enforcement_instruction


        for attemp_generate in range(3):
            try:
                # Generate a message via Gemini
                response = self.client.models.generate_content(
                    model=self.model_id, 
                    contents=full_prompt
                )

                message_packet = {
                    "sender": sender_id,
                    "reciever": reciever_id,
                    "performative": performative,
                    "text": response.text.strip(),
                    "timestamp": datetime.datetime.now().isoformat()
                }
                
                if thread_key not in self.threads:
                    self.threads[thread_key] = []
                self.threads[thread_key].append(message_packet)

                return message_packet
            except Exception as e:
                if "503" in str(e) and attemp_generate < 2:
                    time.sleep(6)
                    continue
                raise e

    def interpret_incoming(self, reciever_id: str, incoming_message:dict, local_lkb: dict, agent_collection):
        """
        The 'Intention Capture' phase. The receiver uses Gemini to decide 
        whether to accept, counter, or trigger an HTN task.
        """

        # History Management
        sender_id = incoming_message['sender']
        thread_key = self._get_thread_key(sender_id, reciever_id)
        history = self.threads.get(thread_key, [])

        formatted_history = "\n".join([
            f"{msg['sender']}: {msg['text']} ({msg['performative']})" 
            for msg in history[-5:]
        ])

        # RAG Search and Formatting the result
        query_text = incoming_message['text']
        search_results = agent_collection.query(query_texts=[query_text], n_results=3)
        task_catalog = ""
        metadatas = search_results.get('metadatas', [[]])[0]
        documents = search_results.get('documents', [[]])[0]
        
        for i in range(len(documents)):
            t_id = metadatas[i].get('task_id', 'Unknown') 
            t_desc = documents[i]
            task_catalog += f"- HTN_TASK_ID: {t_id} | Description: {t_desc}\n"
        
        # This prompt asks Gemini to act as the Decision Maker
        decision_prompt = f"""
        Role: You are {reciever_id}, deciding how to respond to an incoming message.
        Conversation History With {sender_id}: {formatted_history if formatted_history else "No Previous Messages"}
        Local Knowledge (LKB): {json.dumps(local_lkb)}
        
        Incoming Message: "{query_text}"
        Performative: {incoming_message['performative']}

        AVAILABLE HTN TASK IDS (Retrieved from your Task Registry):
        {task_catalog if task_catalog else "No specific tasks found. Consider REJECT or COUNTER."}

        Your Task:
        1. Determine if the sender's request matches one of your HTN_TASK_IDs.
        2. If it matches and LKB constraints allow, choose 'EXECUTE'.
        3. If you need to negotiate terms first, choose 'COUNTER'.
        4. If the request is impossible or outside your capabilities, choose 'REJECT'.
        
        Return ONLY a JSON object:
        {{
            "decision": "EXECUTE" | "COUNTER" | "REJECT",
            "reason": "explanation of your logic",
            "htn_task_id": "The EXACT HTN_TASK_ID from the list above if EXECUTE, else null",
            "counter_proposal": "New terms/constraints if COUNTER, else null"
        }}
        """

        for attempt in range(3):
            try:
                response = self.client.models.generate_content(
                    model=self.model_id,
                    contents=decision_prompt,
                    config={'response_mime_type': 'application/json'}
                )
                
                decision_data = json.loads(response.text)
                
                if thread_key not in self.threads:
                    self.threads[thread_key] = []
                self.threads[thread_key].append({
                    "sender": reciever_id,
                    "reciever": sender_id,
                    "performative": "INTERNAL_DECISION",
                    "text": f"Decided to {decision_data['decision']} because {decision_data['reason']}",
                    "timestamp": datetime.datetime.now().isoformat()
                })
                
                return decision_data
            except Exception as e:
                # Debugging
                print(f"Error = {e}")
                if "503" in str(e) and attempt < 2:
                    time.sleep(6)
                    continue
                raise e