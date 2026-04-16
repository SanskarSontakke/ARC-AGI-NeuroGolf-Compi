import torch
import onnx
import onnxruntime as ort
import numpy as np
from loader import preprocess_grid, postprocess_tensor

def export_to_onnx(model, export_path="model.onnx"):
    """
    Exports a PyTorch model to a static ONNX file.
    """
    model.eval()
    # Create dummy input based on 30x30 one-hot encoding
    dummy_input = torch.randn(1, 10, 30, 30)
    
    torch.onnx.export(
        model,
        dummy_input,
        export_path,
        export_params=True,
        opset_version=18,  # Increased to match supported range (18-25)
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        # Ensure static shapes
        dynamic_axes=None 
    )
    print(f"[Compiler] Model exported to {export_path}")

def validate_onnx(onnx_path, task_json):
    """
    Verifies that the ONNX model correctly transforms ARC train/test examples.
    Returns True if 100% correct.
    """
    session = ort.InferenceSession(onnx_path)
    correct_all = True
    
    for i, ex in enumerate(task_json.get('train', [])):
        # Prep input
        input_tensor = preprocess_grid(ex['input']).numpy()
        
        # Run ONNX inference
        ort_inputs = {session.get_inputs()[0].name: input_tensor}
        ort_outs = session.run(None, ort_inputs)
        output_tensor = torch.from_numpy(ort_outs[0])
        
        # Postprocess and check
        predicted_grid = postprocess_tensor(output_tensor)
        target_grid = ex['output']
        
        # We need to compare only the relevant part (tasks vary in size)
        # But since we padded to 30x30, we should check if the target matches
        # the top-left portion of our prediction.
        th, tw = len(target_grid), len(target_grid[0])
        pred_cropped = [row[:tw] for row in predicted_grid[:th]]
        
        if pred_cropped != target_grid:
            print(f"[Compiler] Failed Example {i+1}")
            correct_all = False
        else:
            print(f"[Compiler] Passed Example {i+1}")
            
    return correct_all

if __name__ == "__main__":
    # Test compilation flow
    from synthesizer import synthesize_model
    identity_weights = np.eye(10).reshape(10, 10, 1, 1).tolist()
    dummy_blueprint = {
        "layers": [
            {
                "type": "Conv2d",
                "in_channels": 10,
                "out_channels": 10,
                "kernel_size": [1, 1],
                "weights": identity_weights,
                "bias": [0]*10
            }
        ]
    }
    model = synthesize_model(dummy_blueprint)
    export_to_onnx(model, "test.onnx")
    # Validation test
    dummy_task = {"train": [{"input": [[1, 2], [3, 4]], "output": [[1, 2], [3, 4]]}]}
    success = validate_onnx("test.onnx", dummy_task)
    print(f"Validation Success: {success}")
