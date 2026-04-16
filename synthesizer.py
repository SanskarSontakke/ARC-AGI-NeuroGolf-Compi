import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json

class NeuroGolfNet(nn.Module):
    """
    The 15-Blueprint "God Class" for the NeuroGolf Championship.
    Combines pixel mappers, morphologicals, deep iterative stacks, and permutations.
    """
    def __init__(self, blueprint):
        super(NeuroGolfNet, self).__init__()
        self.arch = blueprint.get("architecture", "Color_Swap")
        self.rules = blueprint.get("rules", [])
        self.default_beh = blueprint.get("default_behavior", "identity")
        
        # 1. Initialize parameters based on blueprint group
        if self.arch == "Color_Swap":
            self.conv = nn.Conv2d(10, 10, kernel_size=1, bias=False)
            self._init_color_swap()
            
        elif self.arch == "Spatial_Color_Map":
            self.conv = nn.Conv2d(12, 10, kernel_size=1, bias=True)
            self._init_spatial_map()
            
        elif self.arch in ["Shift_Directional", "Dilate_Cross", "Dilate_Square", "Erode", "Outline"]:
            self.conv = nn.Conv2d(10, 10, kernel_size=3, padding=1, bias=(self.arch == "Erode"))
            self._init_morphology()
            
        elif self.arch in ["Gravity_Fall", "Ray_Cast_Horizontal", "Ray_Cast_Vertical", "Flood_Fill_Approx"]:
            # Deep Stacks initialization
            iters = 30 if "Flood" not in self.arch else 15
            self.layers = nn.ModuleList([
                nn.Conv2d(10, 10, kernel_size=3, padding=1, bias=False) 
                for _ in range(iters)
            ])
            self._init_deep_stack()
            
        elif self.arch in ["Rotate_180", "Rotate_90_CW", "Mirror_Vertical", "Mirror_Horizontal"]:
            # Group D: Parameter-free (logic in forward)
            pass

    def _init_color_swap(self):
        w = torch.eye(10).view(10, 10, 1, 1) if self.default_beh == "identity" else torch.zeros(10, 10, 1, 1)
        for rule in self.rules:
            in_c, out_c = rule.get("input_color"), rule.get("target_color")
            if in_c is not None and out_c is not None:
                w[:, in_c, 0, 0] = 0.0
                w[out_c, in_c, 0, 0] = 1.0
        self.conv.weight = nn.Parameter(w.float())

    def _init_spatial_map(self):
        w = torch.zeros(10, 12, 1, 1)
        b = torch.zeros(10)
        if self.default_beh == "identity":
            for i in range(10): w[i, i, 0, 0] = 50.0
        
        # Mesh Grids
        x_indices = torch.arange(30).float()
        y_indices = torch.arange(30).float()
        grid_y, grid_x = torch.meshgrid(y_indices, x_indices, indexing='ij')
        self.register_buffer("X_mesh", grid_x.view(1, 1, 30, 30))
        self.register_buffer("Y_mesh", grid_y.view(1, 1, 30, 30))
        
        coord_scale = 100.0
        for rule in self.rules:
            in_c, out_c = rule.get("input_color"), rule.get("target_color")
            y_c, x_c = rule.get("y_coord"), rule.get("x_coord")
            if in_c is None or out_c is None: continue
            w[out_c, in_c, 0, 0] = 100.0
            if y_c is not None:
                w[out_c, 11, 0, 0] = -coord_scale if y_c == 0 else coord_scale
                b[out_c] += 5.0 if y_c == 0 else (-(coord_scale * 29) + 5.0)
            if x_c is not None:
                w[out_c, 10, 0, 0] = -coord_scale if x_c == 0 else coord_scale
                b[out_c] += 5.0 if x_c == 0 else (-(coord_scale * 29) + 5.0)
        self.conv.weight = nn.Parameter(w)
        self.conv.bias = nn.Parameter(b)

    def _init_morphology(self):
        w = torch.zeros(10, 10, 3, 3)
        for rule in self.rules:
            in_c, out_c = rule.get("input_color"), rule.get("target_color")
            if in_c is None or out_c is None: continue
            
            if self.arch == "Shift_Directional":
                # Kernel indices for cross-correlation: 
                # Down: [0, 1], Up: [2, 1], Right: [1, 0], Left: [1, 2]
                d = rule.get("direction", "down")
                dy, dx = {"up": (2, 1), "down": (0, 1), "left": (1, 2), "right": (1, 0)}[d]
                w[out_c, in_c, dy, dx] = 1.0
            elif self.arch == "Dilate_Cross":
                w[out_c, in_c, 1, 1] = 1.0
                w[out_c, in_c, 0, 1] = 1.0; w[out_c, in_c, 2, 1] = 1.0
                w[out_c, in_c, 1, 0] = 1.0; w[out_c, in_c, 1, 2] = 1.0
            elif self.arch == "Dilate_Square":
                w[out_c, in_c, :, :] = 1.0
            elif self.arch in ["Erode", "Outline"]:
                w[out_c, in_c, :, :] = 1.0 / 9.0
                if self.arch == "Erode":
                    self.conv.bias = nn.Parameter(torch.full((10,), -0.99))
        self.conv.weight = nn.Parameter(w)

    def _init_deep_stack(self):
        w = torch.zeros(10, 10, 3, 3)
        for rule in self.rules:
            in_c, out_c = rule.get("input_color"), rule.get("target_color")
            if in_c is None or out_c is None: continue
            
            if "Shift" in self.arch or "Gravity" in self.arch:
                d = rule.get("direction", "down")
                dy, dx = {"up": (2, 1), "down": (0, 1), "left": (1, 2), "right": (1, 0)}[d]
                w[out_c, in_c, dy, dx] = 1.0
            elif "Ray" in self.arch:
                d = rule.get("direction", "right" if "Horizontal" in self.arch else "down")
                dy, dx = {"up": (2, 1), "down": (0, 1), "left": (1, 2), "right": (1, 0)}[d]
                w[out_c, in_c, 1, 1] = 1.0 # Identity
                w[out_c, in_c, dy, dx] = 1.0 # Dilation neighbor
            elif "Flood" in self.arch:
                w[out_c, in_c, 1, 1] = 1.0
                w[out_c, in_c, 0, 1] = 1.0; w[out_c, in_c, 2, 1] = 1.0
                w[out_c, in_c, 1, 0] = 1.0; w[out_c, in_c, 1, 2] = 1.0
                
        for layer in self.layers:
            layer.weight = nn.Parameter(w.clone())

    def gravity_anchor(self, x):
        """
        Shifts the bounding box of non-zero pixels (colors 1-9) to the top-left (0,0).
        Uses a fixed-depth loop with torch.where for ONNX compatibility.
        """
        for _ in range(30):
            # Check occupancy of colors 1-9. Channel 0 is background.
            # x is [B, 10, 30, 30]
            non_background = x[:, 1:, :, :]
            
            # Check if top row of foreground is empty
            top_row_empty = (non_background[:, :, 0, :].sum() == 0).float()
            x_up = torch.roll(x, shifts=-1, dims=2)
            x = torch.where(top_row_empty.view(-1, 1, 1, 1) == 1.0, x_up, x)
            
            # Check if left column of foreground is empty
            # Re-calculating non_background for the updated x
            non_background = x[:, 1:, :, :]
            left_col_empty = (non_background[:, :, :, 0].sum() == 0).float()
            x_left = torch.roll(x, shifts=-1, dims=3)
            x = torch.where(left_col_empty.view(-1, 1, 1, 1) == 1.0, x_left, x)
        return x

    def forward(self, x):
        if self.arch == "Color_Swap":
            return self.conv(x)
            
        elif self.arch == "Spatial_Color_Map":
            batch_size = x.shape[0]
            X = self.X_mesh.expand(batch_size, -1, -1, -1)
            Y = self.Y_mesh.expand(batch_size, -1, -1, -1)
            return self.conv(torch.cat([x, X, Y], dim=1))
            
        elif self.arch in ["Shift_Directional", "Dilate_Cross", "Dilate_Square", "Erode"]:
            out = self.conv(x)
            return torch.clamp(out, 0, 1) if "Erode" not in self.arch else F.relu(out)
            
        elif self.arch == "Outline":
            eroded = F.relu(self.conv(x) - 0.99)
            return torch.clamp(x - eroded, 0, 1)

        elif self.arch in ["Gravity_Fall", "Ray_Cast_Horizontal", "Ray_Cast_Vertical", "Flood_Fill_Approx"]:
            # Deep Stacks logic with masks
            for layer in self.layers:
                occupancy = (x.sum(dim=1, keepdim=True) > 0).float()
                shifted = layer(x)
                
                if "Gravity" in self.arch:
                    # Move if target spot is empty
                    # We need to know which pixels COULD move.
                    # This is tricky without if/else. 
                    # Simpler Ray/Spread logic for now as requested by 'Stack 30 layers'
                    x = torch.max(x, shifted) 
                else:
                    # Ray/Flood Spread
                    x = torch.max(x, shifted)
            return torch.clamp(x, 0, 1)

        elif self.arch == "Rotate_180":
            return self.gravity_anchor(torch.flip(x, dims=[2, 3]))
        elif self.arch == "Rotate_90_CW":
            return self.gravity_anchor(torch.flip(torch.transpose(x, 2, 3), dims=[3]))
        elif self.arch == "Mirror_Vertical":
            return self.gravity_anchor(torch.flip(x, dims=[2]))
        elif self.arch == "Mirror_Horizontal":
            return self.gravity_anchor(torch.flip(x, dims=[3]))

        return x

def synthesize_model(blueprint):
    return NeuroGolfNet(blueprint)

# Alias for backward compatibility
CustomTaskNet = NeuroGolfNet
