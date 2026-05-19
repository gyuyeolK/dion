#!/bin/bash
# =============================================================================
# Phase 1 v4: Resume-capable 3-seed replication
# -----------------------------------------------------------------------------
# v4 changes from v3:
#   - SKIP runs whose log already has "Peak memory consumption" (= completed)
#   - DION+ now uses qr_method=rcqr (required by dion repo when 
#     replicate_mesh_grad_sync=true, i.e., async/compressed sync mode)
#   - Does NOT regenerate dion_plus_160m.yaml if it exists (user-controlled)
# -----------------------------------------------------------------------------
# Usage: bash phase1_3seed_v4.sh
# =============================================================================

set -e
set -o pipefail

DION_REPO="$HOME/dion/dion"
EXP_DIR="$HOME/dion/additional_exp"
RESULTS_DIR="$EXP_DIR/phase1_results"

# --- Sanity checks ---
test -d "$DION_REPO" || { echo "ERROR: Dion repo not found at $DION_REPO"; exit 1; }
test -f "$DION_REPO/train.py" || { echo "ERROR: train.py not in $DION_REPO"; exit 1; }
grep -q "Seed control (added by phase1 patch)" "$DION_REPO/train.py" \
    || { echo "ERROR: train.py does not have seed patch."; exit 1; }

# Verify DION+ config exists and uses rcqr
DION_PLUS_CFG="$DION_REPO/configs/dion_plus_160m.yaml"
test -f "$DION_PLUS_CFG" || { echo "ERROR: $DION_PLUS_CFG not found. Make sure config exists."; exit 1; }
QR_METHOD=$(grep '^qr_method:' "$DION_PLUS_CFG" | tail -1 | awk '{print $2}')
if [ "$QR_METHOD" != "rcqr" ]; then
    echo "WARNING: DION+ config has qr_method='$QR_METHOD', not 'rcqr'."
    echo "  Async Dion (replicate_mesh_grad_sync=true) requires qr_method=rcqr."
    echo "  Continuing anyway, but expect ValueError from dion repo."
fi
DUPS=$(grep -c '^qr_method:' "$DION_PLUS_CFG")
if [ "$DUPS" -gt 1 ]; then
    echo "ERROR: $DION_PLUS_CFG has $DUPS qr_method lines (must be 1). Clean it up."
    grep -n 'qr_method' "$DION_PLUS_CFG"
    exit 1
fi

mkdir -p "$RESULTS_DIR"

# --- Environment ---
echo "=========================================="
echo "Environment check"
echo "=========================================="
python -c "import torch
print(f'PyTorch: {torch.__version__}')
print(f'GPU count: {torch.cuda.device_count()}')"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo ""
echo "DION+ config: qr_method=$QR_METHOD"
echo ""

cd "$DION_REPO"

# --- Function: check if run is complete ---
is_complete() {
    local logfile="$1"
    [ -f "$logfile" ] && grep -q "Peak memory consumption" "$logfile"
}

# --- Run 3 seeds x 2 optimizers, skipping already-complete runs ---
SEEDS=(42 1337 31415)

echo "=========================================="
echo "Phase 1 v4: resume-capable 3-seed replication"
echo "=========================================="
echo "Seeds:             ${SEEDS[@]}"
echo "Logs:              $RESULTS_DIR/"
echo ""

# First pass: list status
echo "Pre-flight: checking which runs are already complete..."
TODO_RUNS=()
for SEED in "${SEEDS[@]}"; do
    for OPT_PAIR in "muon:muon_160m" "dionplus:dion_plus_160m"; do
        OPT_NAME="${OPT_PAIR%%:*}"
        CFG_NAME="${OPT_PAIR##*:}"
        RUN_NAME="${OPT_NAME}_hsdp_seed${SEED}"
        LOG_FILE="${RESULTS_DIR}/${RUN_NAME}.log"
        if is_complete "$LOG_FILE"; then
            final_val=$(grep -oE "val_loss:[0-9.]+" "$LOG_FILE" | tail -1)
            peak_mem=$(grep "Peak memory" "$LOG_FILE" | head -1 | grep -oE '[0-9]+ MiB')
            echo "  SKIP $RUN_NAME (completed: $final_val, $peak_mem)"
        else
            echo "  TODO $RUN_NAME"
            TODO_RUNS+=("$SEED:$OPT_NAME:$CFG_NAME")
        fi
    done
done
echo ""
echo "Total runs to execute: ${#TODO_RUNS[@]} / 6"
echo ""

if [ "${#TODO_RUNS[@]}" -eq 0 ]; then
    echo "All 6 runs are already complete! Run analyze_phase1.py."
    exit 0
fi

START_TIME=$(date +%s)
RUN_IDX=0

for spec in "${TODO_RUNS[@]}"; do
    SEED="${spec%%:*}"
    rest="${spec#*:}"
    OPT_NAME="${rest%%:*}"
    CFG_NAME="${rest##*:}"
    
    RUN_IDX=$((RUN_IDX + 1))
    RUN_NAME="${OPT_NAME}_hsdp_seed${SEED}"
    LOG_FILE="${RESULTS_DIR}/${RUN_NAME}.log"
    
    echo "[$(date +%H:%M:%S)] [${RUN_IDX}/${#TODO_RUNS[@]}] Starting ${RUN_NAME}..."
    
    # Backup any previous failed log
    if [ -f "$LOG_FILE" ]; then
        mv "$LOG_FILE" "${LOG_FILE}.failed_$(date +%s)"
    fi
    
    if SEED=$SEED torchrun --standalone --nproc_per_node=4 train.py \
        --config "configs/${CFG_NAME}.yaml" \
        --fs_size 2 --dp_size 2 \
        --num_iterations 500 \
        --batch_size 1024 \
        --device_batch_size 8 \
        --no_wandb --no_compile \
        > "$LOG_FILE" 2>&1; then
        echo "[$(date +%H:%M:%S)] [${RUN_IDX}/${#TODO_RUNS[@]}] Finished ${RUN_NAME} OK."
        if grep -q "Peak memory" "$LOG_FILE"; then
            peak_mem=$(grep "Peak memory" "$LOG_FILE" | head -1)
            final_val=$(grep -oE "val_loss:[0-9.]+" "$LOG_FILE" | tail -1)
            echo "  $peak_mem | $final_val"
        fi
    else
        STATUS=$?
        echo "[$(date +%H:%M:%S)] [${RUN_IDX}/${#TODO_RUNS[@]}] FAILED ${RUN_NAME} (exit $STATUS)."
        echo "Last 30 lines of log:"
        tail -n 30 "$LOG_FILE"
        echo ""
        echo "Aborting Phase 1. Inspect log: $LOG_FILE"
        exit $STATUS
    fi
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

echo ""
echo "=========================================="
echo "Remaining ${#TODO_RUNS[@]} runs complete in ${HOURS}h ${MINUTES}m"
echo "=========================================="
echo ""

# Final status check
COMPLETE_COUNT=0
for SEED in "${SEEDS[@]}"; do
    for OPT_PAIR in "muon:muon_160m" "dionplus:dion_plus_160m"; do
        OPT_NAME="${OPT_PAIR%%:*}"
        RUN_NAME="${OPT_NAME}_hsdp_seed${SEED}"
        LOG_FILE="${RESULTS_DIR}/${RUN_NAME}.log"
        if is_complete "$LOG_FILE"; then
            COMPLETE_COUNT=$((COMPLETE_COUNT + 1))
        fi
    done
done

echo "Total complete runs: $COMPLETE_COUNT / 6"
echo ""
if [ "$COMPLETE_COUNT" -eq 6 ]; then
    echo "All 6 runs complete! Next:"
    echo "  python $EXP_DIR/analyze_phase1.py"
fi
