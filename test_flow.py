import time
import requests

BASE_URL = "http://127.0.0.1:8000"

def run_test():
    print("🚀 Triggering Slider: inventory = 0")
    # 1. Update World (This triggers Sales_Bot)
    resp = requests.post(f"{BASE_URL}/update-world", json={"param": "inventory", "value": 0})
    print(f"Response: {resp.json()}")

    # 2. Wait for LLMs and HTN planning to finish (approx 5-8 seconds)
    print("⏳ Waiting for agents to coordinate...")
    time.sleep(8)

    # 3. Fetch the Global Plan Graph
    print("📊 Fetching Global Plan Graph...")
    graph_data = requests.get(f"{BASE_URL}/global-plan").json()
    
    print(f"\nTotal Nodes: {len(graph_data['nodes'])}")
    print(f"Total Edges: {len(graph_data['edges'])}")
    
    for edge in graph_data['edges']:
        print(f"Edge: {edge['source']} --({edge['label']})--> {edge['target']}")

if __name__ == "__main__":
    run_test()