import json
from google import genai
from Agent.Modules.Task_Vector_Store import registry

class CommunicationModule:
    def __init__(self, api_key, model_id):
        """
        Initializes the Gemini client. No local models needed.
        """
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id

    def generate_message(self, sender_agent, recipient_id, task_intent):
        """
        SENDER SIDE (RAG): Maps Task ID -> SOP -> Natural Language via Gemini.
        """
        # 1. Retrieve the specific SOP from the sender's decentralized collection
        context_result = sender_agent.collection.get(ids=[task_intent])
        sop_text = context_result["documents"][0] if context_result["documents"] else "Perform standard departmental procedure."

        # 2. Construct the RAG Prompt
        prompt = f"""
        Role: {sender_agent.ID}
        Task: {task_intent}
        Context: {sop_text}

        Requirement: Write a 1-2 sentence professional request. 
        Crucial: Include key terms from the SOP (e.g., 'phone number', 'verification', or 'database query') 
        so the receiving agent can identify the task.
        """

        # 3. Generate via Gemini
        response = self.client.models.generate_content(
            model=self.model_id, 
            contents=prompt
        )
        
        return {
            "full_message": response.text.strip(),
            "intent": task_intent
        }

    def interpret_incoming(self, receiver_agent, incoming_payload):
        """
        RECEIVER SIDE (Semantic Decoding): NL -> Vector Search -> Task ID Validation.
        """
        # 1. Extract text from the message object
        if isinstance(incoming_payload, dict):
            text_to_interpret = incoming_payload.get("full_message", "")
        else:
            text_to_interpret = str(incoming_payload)

        # 2. PERFORM SEMANTIC SEARCH in the receiver's private collection
        # This replaces the BERT classifier
        search_results = receiver_agent.collection.query(
            query_texts=[text_to_interpret],
            n_results=1
        )

        if not search_results["ids"] or not search_results["ids"][0]:
            return {"task_id": None, "confidence": 0}

        detected_task_id = search_results["ids"][0][0]
        sop_match = search_results["documents"][0][0]

        # 3. GEMINI VERIFICATION: Double-check that the search result makes sense
        verify_prompt = f"""
        Incoming Message: "{text_to_interpret}"
        Matched Internal Task: "{detected_task_id}" (SOP: {sop_match})
        
        Does the message accurately request this specific task? 
        Answer only with a single word: YES or NO.
        """
        
        verification = self.client.models.generate_content(
            model=self.model_id, 
            contents=verify_prompt
        )

        is_valid = "YES" in verification.text.upper()

        return {
            "category": "DELEGATION",
            "task_id": detected_task_id if is_valid else None,
            "confidence": 1.0 if is_valid else 0.0,
            "raw_text": text_to_interpret
        }