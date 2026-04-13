import json
import uuid
from transformers import pipeline, GenerationConfig
import torch

class CommunicationModule:
    def __init__(self, model_path="./agent_brain_local"):
        self.classifier = pipeline("text-classification", model=model_path, tokenizer=model_path)
        
        self.generator = pipeline(
            "text-generation",
            model="HuggingFaceTB/SmolLM-135M-Instruct",
            device_map="auto",
        )
        self.gen_config = GenerationConfig(
            max_new_tokens= 20,
            do_sample = True,
            temperature=0.1
        )
        with open("./label_map.json", "r") as f:
            self.label_map = json.load(f)

    def generate_message(self, recipient_id, lkb_context, sender_id, task_intent):
        """
        Generate natural language message based on HTN task
        """
        prompt = f"""
        System: You are an E-commerce AI Agent ({sender_id}). 
        Task: Communicate with {recipient_id} to perform the task: {task_intent}.
        Context: {lkb_context}
        Requirement: Write a brief, professional natural language message.
        Agent Message:"""

        output = self.generator(
            prompt,
            generation_config=self.gen_config
        )
        print(output)
        generated_text = output[0]['generated_text'].split('Agent Message:')[-1].strip()
        print(generated_text)
        return{
            "full_message": generated_text,
            "intent":task_intent
        }
       
    def interpret_incoming(self, agent_id, lkb_context, incoming_message):
        """
        Uses BERT to classify the raw text into HTN Task IDs Locally
        """
        try:
            msg_obj = json.loads(incoming_message)
            text_to_classify = msg_obj.get("full_message", incoming_message)
        except:
            text_to_classify = incoming_message
        
        prediction = self.classifier(text_to_classify)[0]
        label_idx = int(prediction['label'].split('_')[1])
        task_id = self.label_map[str(label_idx)]

        return{
            "category": "DELEGATION",
            "task_id": task_id,
            "confidence": prediction['score'],
            "raw_text": text_to_classify
        }