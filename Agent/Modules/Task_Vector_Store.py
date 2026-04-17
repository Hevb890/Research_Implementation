import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunctions

class TaskVectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./Vector_DB")
        self.embedding_function = DefaultEmbeddingFunctions()
    
    def initialize_agent_repo(self, agent):
        collection_name = f"repo_{agent.ID}"
        collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function
        )

        for task_id, method_list in agent.planner.methods.items():
            for m in method_list:
                # We only embed the SOP if it exists
                if m.sop:
                    collection.add(
                        ids=[m.task_id], 
                        documents=[m.sop],
                        metadatas=[{"method_name": m.name}]
                    )
                    
        print(f"[SYSTEM] Repo initialized for {agent.ID} with {collection.count()} tasks.")