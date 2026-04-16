#!/bin/bash

# ARC-AGI NeuroGolf Batch Executor
# Automates the processing of all tasks in the data/ directory.

# INSTRUCTIONS:
# 1. Provide execution permissions: chmod +x run_batch.sh
# 2. Run the script: ./run_batch.sh

DATA_DIR="data"

if [ ! -d "$DATA_DIR" ]; then
    echo "❌ Error: Data directory '$DATA_DIR' not found."
    exit 1
fi

echo "🚀 Starting NeuroGolf Batch Run..."

# Iterate over all JSON files in the data directory
for file in "$DATA_DIR"/*.json; do
    filename=$(basename "$file")
    
    # Skip the test_task template
    if [ "$filename" == "test_task.json" ]; then
        continue
    fi
    
    # Extract task ID (remove file extension)
    task_id="${filename%.*}"
    
    echo ""
    echo "===================================================="
    echo "Processing Task: $task_id"
    echo "===================================================="
    
    # Execute the pipeline
    python3 main.py --task "$task_id"
done

echo ""
echo "✅ Batch processing complete. Check the 'output/' directory for ONNX models."
