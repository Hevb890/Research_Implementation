from google import genai
from google.genai import types

class CommunicationModule:
    """
    State-aware LLM module for an autonomous agent.
    Each agent instance owns one of these to talk to peers.
    """
    def __init__(self, api_key, model_id="gemini-2.0-flash"):
        # Initialize the 2026 Unified Client
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id
        
        # Local memory: {recipient_agent_id: [history_of_messages]}
        self.channels = {}

    def generate_message(self, recipient_id, lkb_context, sender_id):
        """
        Generates a targeted message based on the agent's LKB (Local Knowledge Base).
        This is called when the HTN Planner hits a 'TALK' operator.
        """
        if recipient_id not in self.channels:
            self.channels[recipient_id] = []

        # Construct a grounded prompt using the Agent's current LKB state
        # This ensures the LLM doesn't hallucinate facts not present in the sliders
        prompt = f"""
        ROLE: Autonomous Agent {sender_id}
        RECIPIENT: {recipient_id}
        CURRENT STATE CONTEXT: {lkb_context}
        
        TASK: Based on the state above, write a professional coordination message.
        If stock is 0, request a restock. If an order is active, confirm processing.
        Keep it under 2 sentences. No placeholders.
        """

        try:
            # Generate content using the new SDK patterns
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                    max_output_tokens=150
                )
            )
            
            generated_text = response.text
            
            # Save to local outbox history
            self.channels[recipient_id].append(f"OUT: {generated_text}")
            return generated_text

        except Exception as e:
            print(f"[CommModule Error - {sender_id}]: {e}")
            return f"PROTOCOL_ERROR: Unable to reach {recipient_id}"

    def record_incoming(self, sender_id, message):
        """Logs messages received from other agents into the local channel history."""
        if sender_id not in self.channels:
            self.channels[sender_id] = []
        self.channels[sender_id].append(f"IN: {message}")