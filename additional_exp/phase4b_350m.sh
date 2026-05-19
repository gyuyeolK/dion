#!/bin/bash
# =============================================================================
# Phase 4b: 350M GPT, T=500 (scale generalization)
# -----------------------------------------------------------------------------
# Goal: verify that DION+'s practical Pareto dominance generalizes to 350M.
# Addresses paper Limitation L1 (scale), staying within d_model <= 2000 where
# alpha=1 is the recommended setting per the paper's positioning.
#
# Architecture: n_layer=24, n_head=16, model_dim=1024 (~350M params)
# Setup: 2 optimizers x 1 seed (42) x T=500 steps
# Memory: device_batch_size=4 to fit RTX 3090's 24GB
# Expected runtime: ~3-4h per run x 2 = ~7h total (OOM risk -> see fallback below)
#
# WARNING: 350M on 24GB RTX 3090 is tight. If OOM occurs in the first 50 steps,
#          edit configs/{muon,dion_plus}_350m.yaml and set device_batch_size: 2
#          (step time will double, total ~14h).
# =============================================================================

set -e
set -o pipefail

DION_REPO="$HOME/dion/dion"
EXP_DIR="$HOME/dion/additional_exp"
RESULTS_DIR="$EXP_DIR/phase4b_results"

test -d "$DION_REPO" || { echo "ERROR: $DION_REPO not found"; exit 1; }
cd "$DION_REPO"

# Build 350M variant of an existing 160M config by editing the architecture fields.
build_350m_config() {
    local SRC="$1"
    local DST="$2"
    cp "$SRC" "$DST"
    sed -i 's/^model_dim:.*/model_dim: 1024/'        "$DST"
    sed -i 's/^n_layer:.*/n_layer: 24/'              "$DST"
    sed -i 's/^n_head:.*/n_head: 16/'                "$DST"
    sed -i 's/^device_batch_size:.*/device_batch_size: 4/' "$DST"
    # batch_size stays at 1024; grad_accum auto-adjusts to 1024/(4*4)=64 in trainer.
}

# Create 350M configs (once)
if [ ! -f configs/muon_350m.yaml ]; then
    echo "Building configs/muon_350m.yaml..."
    build_350m_config configs/muon_160m.yaml configs/muon_350m.yaml
    echo "  Architecture fields in new config:"
    grep -E '^(model_dim|n_layer|n_head|device_batch_size):' configs/muon_350m.yaml | sed 's/^/    /'
fi
if [ ! -f configs/dion_plus_350m.yaml ]; then
    echo "Building configs/dion_plus_350m.yaml..."
    build_350m_config configs/dion_plus_160m.yaml configs/dion_plus_350m.yaml
    echo "  Architecture + DION+ fields in new config:"
    grep -E '^(model_dim|n_layer|n_head|device_batch_size|qr_method|ortho_fraction|replicate_mesh_grad_sync):' \
        configs/dion_plus_350m.yaml | sed 's/^/    /'
fi

mkdir -p "$RESULTS_DIR"

echo ""
echo "=========================================="
echo "Phase 4b: 350M, T=500 scale generalization"
echo "=========================================="
echo "Results: $RESULTS_DIR"
echo ""

is_complete() {
    local logfile="$1"
    [ -f "$logfile" ] && grep -q "Peak memory consumption" "$logfile"
}

SEEDS=(42)
TODO_RUNS=()

for SEED in "${SEEDS[@]}"; do
    for OPT_PAIR in "muon:muon_350m" "dionplus:dion_plus_350m"; do
        OPT_NAME="${OPT_PAIR%%:*}"
        CFG_NAME="${OPT_PAIR##*:}"
        RUN_NAME="${OPT_NAME}_hsdp_350M_seed${SEED}"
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
echo "WARNING: 350M is OOM-prone on RTX 3090. Watch the first 50 steps closely."
echo "         If OOM: sed -i 's/^device_batch_size: 4/device_batch_size: 2/' configs/{muon,dion_plus}_350m.yaml"
echo ""

if [ "${#TODO_RUNS[@]}" -eq 0 ]; then
    echo "All runs complete. Run: python $EXP_DIR/analyze_phase4.py --variant 350M"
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
    RUN_NAME="${OPT_NAME}_hsdp_350M_seed${SEED}"
    LOG_FILE="${RESULTS_DIR}/${RUN_NAME}.log"

    echo "[$(date +%H:%M:%S)] [${RUN_IDX}/${#TODO_RUNS[@]}] Starting ${RUN_NAME}..."

    if [ -f "$LOG_FILE" ]; then
        mv "$LOG_FILE" "${LOG_FILE}.failed_$(date +%s)"
    fi

    if SEED=$SEED torchrun --standalone --nproc_per_node=4 train.py \
        --config "configs/${CFG_NAME}.yaml" \
        --fs_size 2 --dp_size 2 \
        --num_iterations 500 \
        --batch_size 1024 \
        --device_batch_size 4 \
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
        echo ""
        echo "If 'CUDA out of memory': edit configs and reduce device_batch_size:"
        echo "  sed -i 's/^device_batch_size: 4/device_batch_size: 2/' configs/${CFG_NAME}.yaml"
        echo "  bash $0  # to resume"
        exit $STATUS
    fi
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
echo ""
echo "Phase 4b complete in ${HOURS}h ${MINUTES}m."
echo "Next: python $EXP_DIR/analyze_phase4.py --variant 350M"
