import os
import json
from google import genai
from dotenv import load_dotenv

load_dotenv()

def design_network(logical_rule_str):
    """
    Translates a logical rule into a high-level color-mapping blueprint.
    Offloads weight calculation to Python for reliability.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {"error": "GEMINI_API_KEY not found in environment."}
    
    client = genai.Client(api_key=api_key)
    
    system_prompt = (
        "You are an expert PyTorch compiler for the NeuroGolf Championship. You receive a "
        "logical rule for transforming a 30x30 image grid (10 one-hot encoded colors).\n\n"
        "Your job is to identify the single most appropriate architecture from the 15 blueprints below "
        "and output a JSON object specifying the mapping rules.\n\n"
        "--- GROUP A: Pixel Mappers ---\n"
        "1. 'Color_Swap': Simple color-to-color mapping.\n"
        "2. 'Spatial_Color_Map': Color mapping based on X/Y coordinates.\n\n"
        "--- GROUP B: Local Morphologicals ---\n"
        "3. 'Shift_Directional': Moves a color 1 pixel Up, Down, Left, or Right.\n"
        "4. 'Dilate_Cross': Expands a color in a plus-sign shape (+1 pixel N/S/E/W).\n"
        "5. 'Dilate_Square': Expands a color in all 8 directions (+1 pixel square).\n"
        "6. 'Erode': Removes the outer boundary of a shape.\n"
        "7. 'Outline': Extracts the boundary/hollows out a shape.\n\n"
        "--- GROUP C: Deep Stacks (Iterative) ---\n"
        "8. 'Gravity_Fall': Moves pixels down until they hit obstacles (Falling Sand).\n"
        "9. 'Ray_Cast_Horizontal': Draws a horizontal line until it hits a boundary.\n"
        "10. 'Ray_Cast_Vertical': Draws a vertical line until it hits a boundary.\n"
        "11. 'Flood_Fill_Approx': Fills hollow interior spaces.\n\n"
        "--- GROUP D: Zero-Cost Permutations ---\n"
        "12. 'Rotate_180', 13. 'Rotate_90_CW', 14. 'Mirror_Vertical', 15. 'Mirror_Horizontal'.\n\n"
        "Constraints:\n"
        "- For Shift/Ray, provide a 'direction' (e.g., 'down', 'up', 'left', 'right').\n"
        "- For Dilate/Erode, provide a 3x3 'kernel' if custom, or defaults apply.\n"
        "- For Ray/Flood, specify 'mask_colors' to define boundaries."
    )
    
    response_schema = {
        "type": "OBJECT",
        "properties": {
            "architecture": {
                "type": "STRING", 
                "enum": [
                    "Color_Swap", "Spatial_Color_Map",
                    "Shift_Directional", "Dilate_Cross", "Dilate_Square", "Erode", "Outline",
                    "Gravity_Fall", "Ray_Cast_Horizontal", "Ray_Cast_Vertical", "Flood_Fill_Approx",
                    "Rotate_180", "Rotate_90_CW", "Mirror_Vertical", "Mirror_Horizontal"
                ]
            },
            "rules": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "input_color": {"type": "INTEGER"},
                        "target_color": {"type": "INTEGER"},
                        "y_coord": {"type": "INTEGER", "nullable": True},
                        "x_coord": {"type": "INTEGER", "nullable": True},
                        "direction": {"type": "STRING", "enum": ["up", "down", "left", "right"]},
                        "kernel": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "NUMBER"}}},
                        "mask_colors": {"type": "ARRAY", "items": {"type": "INTEGER"}}
                    }
                }
            },
            "default_behavior": {"type": "STRING", "enum": ["identity", "zero"]}
        },
        "required": ["architecture", "default_behavior"]
    }
    
    try:
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite-preview",
            contents=f"Rule: {logical_rule_str}\n\nOutput strictly valid JSON mapping rules.",
            config={
                "system_instruction": system_prompt,
                "response_mime_type": "application/json",
                "response_schema": response_schema
            }
        )
        
        return json.loads(response.text)
        
    except Exception as e:
        return {"error": f"Error connecting to Gemini API (google-genai): {str(e)}"}

if __name__ == "__main__":
    print("architect.py (rule-based) loaded.")
