import os
import shutil
import requests
import json

# List of color-mapping tasks suitable for 1x1 or 3x3 Convolutions
TASK_IDS = [
    'a85d4709', 'c8f0f002', 'b1948b0a', 'd037b0a7', 'a2fd1cf0', 
    '6d75e8bb', '44f52bb0', '543a7ed5', '1e0a9b12', '3af2c5a8', 
    '9dfd58ce', '25d8a9c8', '50cb2852', '6150a2bd', '8be77c9e', 
    '0d3d703e', '11852cab', '178fcbfb', '1b2d620e', '234bbc79',
    '3aa6fb7a', 'ea32f347', 'bd4472b8', '3906de3d', '2b8aad70'
]

BASE_URL = "https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training/"

def fetch_tasks():
    """Clears and downloads specific color-mapping tasks from GitHub."""
    # 1. Clear existing data to ensure a clean local-task-only run
    if os.path.exists("data"):
        print("[Data Fetcher] Clearing old task data...")
        shutil.rmtree("data")
    os.makedirs("data", exist_ok=True)
    
    # 2. Download the new strictly local tasks
    print("[Data Fetcher] Starting downloads...")
    for task_id in TASK_IDS:
        url = f"{BASE_URL}{task_id}.json"
        dest_path = f"data/{task_id}.json"
        
        try:
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()
            
            with open(dest_path, "w") as f:
                json.dump(data, f, indent=2)
            print(f"✅ Successfully saved: {dest_path}")
            
        except Exception as e:
            print(f"❌ Failed to download {task_id}: {e}")

if __name__ == "__main__":
    fetch_tasks()
