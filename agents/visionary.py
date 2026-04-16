import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

def analyze_task(task_json_str):
    """
    Analyzes an ARC-AGI task and outputs a concise logical rule in plain English.
    Uses the modern google-genai SDK.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Error: GEMINI_API_KEY not found in environment."
    
    # Initialize the new GenAI Client
    client = genai.Client(api_key=api_key)
    
    system_prompt = (
        "You are an expert logical reasoning system. You will be given a JSON string of "
        "ARC-AGI input/output grids. Your job is to analyze the transformation and output "
        "a concise, step-by-step logical rule in plain English explaining exactly how to "
        "map the input to the output. Do not write code."
    )
    
    try:
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite-preview",
            contents=task_json_str,
            config={"system_instruction": system_prompt}
        )
        return response.text
    except Exception as e:
        return f"Error connecting to Gemini API (google-genai): {str(e)}"

if __name__ == "__main__":
    test_json = '{"train": [{"input": [[1]], "output": [[2]]}]}'
    print("visionary.py (google-genai) loaded.")
