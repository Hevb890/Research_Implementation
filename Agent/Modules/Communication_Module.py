from google import genai
from typing import Dict, List, Optional
from Agent.Modules.Task_Vector_Store import registry
import datetime
import json

class CommunicationModule:
    def __init__(self, api_key, model_id):
        """
        Initializes the Gemini client. No local models needed.
        """
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id
        self.threads: Dict[tuple, List[dict]] = {}

    def _get_thread_key(self, sender:str, reciever: str) -> tuple:
        return tuple(sorted([sender, reciever]))

    def generate_message(self, sender_id: str, reciever_id: str, performative: str, content: str, constraints: str) -> dict:
        """
        Gemini-powered message generation that considers context and persona.
        Performatives: CFP, PROPOSE, ACCEPT, REJECT, REFUSE
        """
        thread_key = self._get_thread_key(sender_id, reciever_id)
        history = self.threads.get(thread_key,[])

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

        # Generate a message via Gemini
        response = self.client.models.generate_content(
            model=self.model_id, 
            contents=prompt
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

    def interpret_incoming(self, reciever_id: str, incoming_message:dict, local_lkb: dict):
        """
        The 'Intention Capture' phase. The receiver uses Gemini to decide 
        whether to accept, counter, or trigger an HTN task.
        """
        # This prompt asks Gemini to act as the Decision Maker
        decision_prompt = f"""
        Agent: {reciever_id}
        Local Knowledge: {local_lkb}
        Incoming Message: {incoming_message['text']}
        Performative: {incoming_message['performative']}

        Task:
        1. Capture the sender's intention.
        2. Compare it against your Local Knowledge.
        3. Decide: 
           - 'EXECUTE': If terms are acceptable, provide the HTN Task ID.
           - 'COUNTER': If terms are bad, provide new constraints for a counter-offer.
           - 'REJECT': If impossible.
        
        Return ONLY a JSON object:
        {{
            "decision": "EXECUTE" | "COUNTER" | "REJECT",
            "reason": "short explanation",
            "htn_task_id": "ID if EXECUTE, else null",
            "counter_proposal": "New terms if COUNTER, else null"
        }}
        """

        decision_response = self.client.models.generate_content(
            model=self.model_id,
            contents=decision_prompt,
            config={'response_mime_type': 'application/json'}
        )
        
        return json.loads(decision_response.text)