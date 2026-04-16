from dotenv import load_dotenv
load_dotenv()

import argparse
import sys
import os
import json
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from loader import load_task, print_grid, preprocess_grid
from agents.visionary import analyze_task
from agents.architect import design_network
from synthesizer import synthesize_model
from compiler import export_to_onnx, validate_onnx

console = Console()

def run_pipeline(task_id, data_dir="data"):
    console.print(Panel(f"[bold cyan]ARC-AGI NeuroGolf Pipeline[/]\n[yellow]Task ID: {task_id}[/]", expand=False))
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
        ) as progress:
            
            # 1. Load Data
            task_loading = progress.add_task(description="Loading task JSON...", total=None)
            task_json = load_task(task_id, data_dir)
            progress.update(task_loading, completed=True)
            console.print(f"Loaded task {task_id} with {len(task_json['train'])} examples.")

            # 2. Visionary Analysis
            vis_task = progress.add_task(description="Visionary: Deducing logic...", total=None)
            logic = analyze_task(json.dumps(task_json))
            progress.update(vis_task, completed=True)
            console.print(Panel(f"[bold green]Visionary Deduction:[/]\n{logic}", title="Logic Output"))

            # 3. Architecture Blueprint
            arch_task = progress.add_task(description="Architect: Designing neural circuit...", total=None)
            blueprint = design_network(logic)
            progress.update(arch_task, completed=True)
            
            if "error" in blueprint:
                raise ValueError(f"Architect Agent failed: {blueprint['error']}")
            console.print("[blue]Blueprint generated successfully.[/]")

            # 4. Synthesis
            syn_task = progress.add_task(description="Synthesizer: Building PyTorch model...", total=None)
            model = synthesize_model(blueprint)
            progress.update(syn_task, completed=True)
            console.print("[magenta]Neural circuit synthesized.[/]")

            # 5. Compilation
            comp_task = progress.add_task(description="Compiler: Exporting to ONNX...", total=None)
            onnx_file = f"output/{task_id}.onnx"
            os.makedirs("output", exist_ok=True)
            export_to_onnx(model, onnx_file)
            progress.update(comp_task, completed=True)

            # 6. Validation
            val_task = progress.add_task(description="Validator: Checking functional correctness...", total=None)
            is_valid = validate_onnx(onnx_file, task_json)
            progress.update(val_task, completed=True)

            if is_valid:
                console.print(Panel(f"[bold white on green] SUCCESS [/]\nTask {task_id} solved! File: {onnx_file}", expand=False))
            else:
                console.print(Panel(f"[bold white on red] FAILURE [/]\nTask {task_id} logic failed validation.", expand=False))

    except Exception as e:
        console.print(Panel(f"[bold white on red] TASK FAILED [/]\nReason: {str(e)}", expand=False))
        # Exit the function gracefully so the batch runner can continue
        return

def main():
    parser = argparse.ArgumentParser(description="ARC-AGI NeuroGolf Pipeline")
    parser.add_argument("--task", type=str, required=True, help="ARC Task ID (e.g. 00d62c1b)")
    parser.add_argument("--data", type=str, default="data", help="Directory containing ARC JSON files")
    
    args = parser.parse_args()
    
    run_pipeline(args.task, args.data)

if __name__ == "__main__":
    main()
