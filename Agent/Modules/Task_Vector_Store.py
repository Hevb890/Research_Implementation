import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

class TaskVectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./Vector_DB")
        self.embedding_function = DefaultEmbeddingFunction()
    
    def initialize_agent_repo(self, agent):
        collection_name = f"repo_{agent.ID}"
        collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function
        )

        # Clear existing data to avoid stale task mappings
        if collection.count() > 0:
            collection.delete(ids=collection.get()['ids'])

        for task_id, method_list in agent.planner.methods.items():
            for m in method_list:
                if m.sop:
                    # We use a unique ID for Chroma, but store the 'task_id' 
                    # in metadata so the LLM can extract the dictionary key easily.
                    collection.add(
                        ids=[f"{agent.ID}_{task_id}_{m.name}"], 
                        documents=[m.sop],
                        metadatas=[{
                            "task_id": task_id,  # This matches your stock_methods keys
                            "method_name": m.name
                        }]
                    )
        
        print(f"[SYSTEM] Repo initialized for {agent.ID} with {collection.count()} tasks.")
        return collection

registry = TaskVectorStore()