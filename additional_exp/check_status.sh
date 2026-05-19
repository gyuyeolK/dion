#!/bin/bash
# Quick status check for Phase 1 runs (v3)
RESULTS_DIR="$HOME/dion/additional_exp/phase1_results"

echo "=========================================="
echo "Phase 1 v3 status check"
echo "=========================================="

echo ""
echo "--- Running processes ---"
RUNNING=$(ps aux | grep -E "phase1_3seed|torchrun.*train.py" | grep -v grep)
if [ -z "$RUNNING" ]; then
    echo "  No phase1 process running."
else
    echo "$RUNNING" | head -5
fi

echo ""
echo "--- GPU status ---"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

echo ""
echo "--- Log files in $RESULTS_DIR ---"
if [ -d "$RESULTS_DIR" ]; then
    n=$(ls "$RESULTS_DIR"/*.log 2>/dev/null | wc -l)
    echo "  Found $n log files (target: 6)"
    for f in "$RESULTS_DIR"/*.log; do
        if [ -f "$f" ]; then
            size=$(stat --printf="%s" "$f")
            lines=$(wc -l < "$f")
            # Dion uses 'step:N/T val_loss:X' lines
            last_step=$(grep -oE "step:[0-9]+/[0-9]+" "$f" | tail -1 || echo "no step")
            last_val=$(grep -oE "val_loss:[0-9.]+|val_loss=[0-9.]+" "$f" | tail -1 || echo "no val")
            peak=$(grep "Peak memory" "$f" | tail -1 || echo "no peak yet")
            echo "  $(basename $f):"
            echo "    ${size} bytes, ${lines} lines"
            echo "    last: $last_step | $last_val"
            [ -n "$peak" ] && echo "    $peak"
        fi
    done
else
    echo "  Directory does not exist yet."
fi

echo ""
echo "=========================================="
echo "Next:"
echo "  - if all 6 logs are complete (Peak memory printed): python analyze_phase1.py"
echo "  - if currently running: wait, run this script again later"
echo "  - if any run failed: inspect log, restart that one"
echo "=========================================="
