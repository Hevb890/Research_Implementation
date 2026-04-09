import json
import uuid
from google import genai

class CommunicationModule:
    def __init__(self, api_key, model_id="gemini-2.0-flash"):
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id
        # Local memory: {agent_id: [history_of_messages]}
        self.channels = {}

    def generate_message(self, recipient_id, lkb_context, sender_id, task_intent):
        """
        UNIVERSAL GENERATOR: 
        Handles Requests (with IDs), Delegations, and Status Updates.
        """
        if recipient_id not in self.channels:
            self.channels[recipient_id] = []

        # Logic: If the intent is a request, we need a unique ID to track the response
        is_request = "REQUEST" in task_intent.upper()
        corr_id = f"REQ-{str(uuid.uuid4())[:6]}" if is_request else None

        prompt = f"""
        ROLE: {sender_id}
        RECIPIENT: {recipient_id}
        LKB_CONTEXT: {lkb_context}
        TASK_INTENT: {task_intent}
        CORRELATION_ID: {corr_id if corr_id else "N/A"}
        
        INSTRUCTIONS:
        Output ONLY a JSON object.
        1. If it's a REQUEST, include 'corr_id' and 'parameter_needed'.
        2. If it's a DELEGATION, include 'task_id' and 'data_payload'.
        3. If it's INFO, include 'status_update'.
        
        Example: {{"type": "REQUEST", "corr_id": "{corr_id}", "parameter": "shipping_fee"}}
        """

        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt
            )
            
            # Clean and parse the response
            clean_json = response.text.strip().replace("```json", "").replace("```", "")
            message_data = json.loads(clean_json)
            
            # Record in outbox
            self.channels[recipient_id].append(f"OUT: {clean_json}")
            # Debugging
            print(clean_json)
            # Return both the text and the ID so the Agent can update its 'pending' list
            return {
                "full_message": clean_json,
                "corr_id": corr_id,
                "intent": task_intent
            }

        except Exception as e:
            print(f"[CommModule Error - {sender_id}]: {e}")
            return {"error": "PROTOCOL_ERROR"}

    def interpret_incoming(self, agent_id, lkb_context, incoming_message):
        """
        THE DECENTRALIZED EAR:
        Parses raw text to decide if the HTN should Resume or Start New.
        """
        prompt = f"""
        AGENT_ID: {agent_id}
        CONTEXT: {lkb_context}
        INCOMING: "{incoming_message}"
        
        TASK: JSON ONLY output.
        - category: 'RESPONSE' (if it answers a pending request), 'DELEGATION' (if new task), or 'INFO'.
        - task_id: The HTN task to trigger.
        - extracted_value: The specific data provided.
        - corr_id: The ID if it's a response.
        """
        try:
            response = self.client.models.generate_content(model=self.model_id, contents=prompt)
            print(response.text)
            clean_json = response.text.strip().replace("```json", "").replace("```", "")
            return json.loads(clean_json)
        except Exception as e:
            print(e)
            return {"category": "INFO"}