#!/bin/bash
# =============================================================================
# Phase 4a: T=2000 long horizon training (162M model)
# -----------------------------------------------------------------------------
# Goal: verify that DION+'s practical Pareto dominance over Muon HSDP holds
# at a longer horizon than the T=500 used in Phase 1.
# Addresses paper Limitation L3 (short horizon).
#
# Architecture: same 162M GPT used in Phase 1 (configs/{muon,dion_plus}_160m.yaml)
# Setup: 2 optimizers x 1 seed (42) x T=2000 steps
# Expected runtime: ~7-8h per run x 2 = ~16h total on 4xRTX 3090 HSDP
# =============================================================================

set -e
set -o pipefail

DION_REPO="$HOME/dion/dion"
EXP_DIR="$HOME/dion/additional_exp"
RESULTS_DIR="$EXP_DIR/phase4a_results"

test -d "$DION_REPO" || { echo "ERROR: $DION_REPO not found"; exit 1; }
mkdir -p "$RESULTS_DIR"

cd "$DION_REPO"

# Sanity checks
test -f configs/muon_160m.yaml      || { echo "ERROR: missing configs/muon_160m.yaml"; exit 1; }
test -f configs/dion_plus_160m.yaml || { echo "ERROR: missing configs/dion_plus_160m.yaml"; exit 1; }

# Verify DION+ config has qr_method=rcqr (from Phase 1)
QR_COUNT=$(grep -c "^qr_method:" configs/dion_plus_160m.yaml || true)
if [ "$QR_COUNT" != "1" ]; then
    echo "WARNING: configs/dion_plus_160m.yaml has $QR_COUNT qr_method lines (expected 1)"
    grep "^qr_method:" configs/dion_plus_160m.yaml
fi

echo ""
echo "=========================================="
echo "Phase 4a: 162M, T=2000 long horizon"
echo "=========================================="
echo "Results: $RESULTS_DIR"
echo ""

# Resume-aware: skip runs whose log already shows completion.
is_complete() {
    local logfile="$1"
    [ -f "$logfile" ] && grep -q "Peak memory consumption" "$logfile"
}

SEEDS=(42)
TODO_RUNS=()

for SEED in "${SEEDS[@]}"; do
    for OPT_PAIR in "muon:muon_160m" "dionplus:dion_plus_160m"; do
        OPT_NAME="${OPT_PAIR%%:*}"
        CFG_NAME="${OPT_PAIR##*:}"
        RUN_NAME="${OPT_NAME}_hsdp_T2000_seed${SEED}"
        LOG_FILE="${RESULTS_DIR}/${RUN_NAME}.log"
        if is_complete "$LOG_FILE"; then
            final_val=$(grep -oE "val_loss[=:][0-9.]+" "$LOG_FILE" | tail -1)
            peak_mem=$(grep "Peak memory" "$LOG_FILE" | head -1 | grep -oE '[0-9]+ MiB')
            echo "  SKIP $RUN_NAME  (completed: $final_val, $peak_mem)"
        else
            echo "  TODO $RUN_NAME"
            TODO_RUNS+=("$SEED:$OPT_NAME:$CFG_NAME")
        fi
    done
done

echo ""
echo "Total runs to execute: ${#TODO_RUNS[@]} / 2"
echo "Expected per-run time: ~7-8h | total: ~$((${#TODO_RUNS[@]} * 8))h"
echo ""

if [ "${#TODO_RUNS[@]}" -eq 0 ]; then
    echo "All runs complete. Run: python $EXP_DIR/analyze_phase4.py --variant long_horizon"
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
    RUN_NAME="${OPT_NAME}_hsdp_T2000_seed${SEED}"
    LOG_FILE="${RESULTS_DIR}/${RUN_NAME}.log"

    echo "[$(date +%H:%M:%S)] [${RUN_IDX}/${#TODO_RUNS[@]}] Starting ${RUN_NAME}..."

    # Archive any previous (failed) log before starting
    if [ -f "$LOG_FILE" ]; then
        mv "$LOG_FILE" "${LOG_FILE}.failed_$(date +%s)"
    fi

    if SEED=$SEED torchrun --standalone --nproc_per_node=4 train.py \
        --config "configs/${CFG_NAME}.yaml" \
        --fs_size 2 --dp_size 2 \
        --num_iterations 2000 \
        --batch_size 1024 \
        --device_batch_size 8 \
        --no_wandb --no_compile \
        > "$LOG_FILE" 2>&1; then
        echo "[$(date +%H:%M:%S)] [${RUN_IDX}/${#TODO_RUNS[@]}] Finished ${RUN_NAME}."
        if grep -q "Peak memory" "$LOG_FILE"; then
            peak_mem=$(grep "Peak memory" "$LOG_FILE" | head -1)
            final_val=$(grep -oE "val_loss[=:][0-9.]+" "$LOG_FILE" | tail -1)
            echo "  $peak_mem | $final_val"
        fi
    else
        STATUS=$?
        echo "[$(date +%H:%M:%S)] FAILED ${RUN_NAME} (exit $STATUS). Last 30 log lines:"
        tail -n 30 "$LOG_FILE"
        exit $STATUS
    fi
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
echo ""
echo "Phase 4a complete in ${HOURS}h ${MINUTES}m."
echo "Next: python $EXP_DIR/analyze_phase4.py --variant long_horizon"
