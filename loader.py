import json
import torch
import numpy as np
from pathlib import Path

def load_task(task_id, data_dir="data"):
    """Loads an ARC-AGI task JSON file."""
    path = Path(data_dir) / f"{task_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Task {task_id} not found in {data_dir}")
    
    with open(path, 'r') as f:
        return json.load(f)

def preprocess_grid(grid, size=(30, 30)):
    """
    Converts a 2D integer grid to a one-hot encoded tensor [1, 10, H, W].
    Pads with 0 (color 0) to reach target size if necessary.
    """
    h, w = len(grid), len(grid[0])
    target_h, target_w = size
    
    # Create empty grid of target size
    padded_grid = np.zeros(size, dtype=int)
    
    # Fill with actual data (top-left aligned)
    # Note: In ARC, sometimes gravity or alignment matters. 
    # For simplicity, we align to top-left.
    actual_h = min(h, target_h)
    actual_w = min(w, target_w)
    padded_grid[:actual_h, :actual_w] = np.array(grid)[:actual_h, :actual_w]
    
    # Convert to one-hot: [10, 30, 30]
    tensor = torch.zeros((10, target_h, target_w))
    for c in range(10):
        tensor[c][padded_grid == c] = 1.0
        
    return tensor.unsqueeze(0)  # Add batch dimension: [1, 10, 30, 30]

def postprocess_tensor(tensor):
    """
    Converts a one-hot encoded tensor [1, 10, H, W] back to a 2D integer list.
    Uses argmax to find the most likely color.
    """
    # Remove batch dim and argmax over channels
    grid_tensor = torch.argmax(tensor.squeeze(0), dim=0)
    return grid_tensor.detach().cpu().numpy().tolist()

def print_grid(grid):
    """Pretty prints a grid for debugging."""
    from rich.console import Console
    from rich.table import Table
    
    console = Console()
    table = Table(show_header=False, show_edge=True, padding=0)
    
    # Define color mapping for ARC (0-9)
    # 0: black, 1: blue, 2: red, 3: green, 4: yellow, 5: grey, 6: magenta, 7: orange, 8: cyan, 9: maroon
    colors = ["black", "blue", "red", "green", "yellow", "grey", "magenta", "orange", "cyan", "maroon"]
    
    for row in grid:
        render_row = []
        for val in row:
            color = colors[val % 10]
            render_row.append(f"[{color}]■[/]")
        table.add_row(*render_row)
    
    console.print(table)

if __name__ == "__main__":
    # Test with a dummy grid
    dummy = [[1, 2], [3, 0]]
    tensor = preprocess_grid(dummy)
    print(f"Tensor shape: {tensor.shape}")
    reconstructed = postprocess_tensor(tensor)
    print("Reconstructed (top-left of 30x30):")
    print([row[:2] for row in reconstructed[:2]])
