#!/bin/bash
# =============================================================================
# Phase 1 v3: 3-seed replication of DION+ vs Muon HSDP (matches dion repo CLI)
# -----------------------------------------------------------------------------
# v3 changes from v2:
#   - SEED via environment variable (train.py was patched to read os.environ['SEED'])
#   - No --run_name / --seed CLI args (dion repo doesn't accept them)
#   - --no_compile (avoids triton AttrsDescriptor ImportError)
#   - --no_wandb (skips wandb config dependency)
#   - --batch_size 1024 (total batch matches paper)
#   - --device_batch_size 8 (fits 4xRTX 3090 with stale memory on GPU 0)
#   - DION+ config keys match dion repo: qr_method, replicate_mesh_grad_sync
# -----------------------------------------------------------------------------
# Hardware: 4x RTX 3090 PCIe (with ~3.4GB stale memory on GPU 0)
# Cost: ~4 hours/run x 6 runs = ~24 hours total
# =============================================================================

set -e
set -o pipefail

# --- Configuration (absolute paths) ---
DION_REPO="$HOME/dion/dion"
EXP_DIR="$HOME/dion/additional_exp"
RESULTS_DIR="$EXP_DIR/phase1_results"

# --- Sanity checks ---
test -d "$DION_REPO" || { echo "ERROR: Dion repo not found at $DION_REPO"; exit 1; }
test -f "$DION_REPO/train.py" || { echo "ERROR: train.py not in $DION_REPO"; exit 1; }
grep -q "Seed control (added by phase1 patch)" "$DION_REPO/train.py" \
    || { echo "ERROR: train.py does not have seed patch. Re-apply seed patch first."; exit 1; }

mkdir -p "$RESULTS_DIR"
echo "Results will go to: $RESULTS_DIR"
echo ""

# --- Environment ---
echo "=========================================="
echo "Environment check"
echo "=========================================="
python -c "import torch
print(f'PyTorch: {torch.__version__}')
print(f'GPU count: {torch.cuda.device_count()}')"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo ""

# --- Verify base configs ---
cd "$DION_REPO"
test -f configs/muon_160m.yaml || { echo "ERROR: configs/muon_160m.yaml not found"; exit 1; }
test -f configs/dion_160m.yaml || { echo "ERROR: configs/dion_160m.yaml not found"; exit 1; }

# --- Create DION+ config: alpha=1, qr_method=cqr, replicate_mesh_grad_sync, no mixed precision ---
# Per dion repo: --qr_method {qr,cqr,rcqr}, --replicate_mesh_grad_sync, --mixed_precision (flag)
if [ ! -f configs/dion_plus_160m.yaml ]; then
    echo "Creating configs/dion_plus_160m.yaml..."
    cp configs/dion_160m.yaml configs/dion_plus_160m.yaml

    # Edit yaml -- use sed since yaml here is simple key: value
    # 1) alpha = 1.0 (ortho_fraction)
    if grep -q '^ortho_fraction:' configs/dion_plus_160m.yaml; then
        sed -i 's/^ortho_fraction:.*/ortho_fraction: 1.0/' configs/dion_plus_160m.yaml
    else
        echo 'ortho_fraction: 1.0' >> configs/dion_plus_160m.yaml
    fi
    # 2) qr_method = cqr (Cholesky-QR backend)
    if grep -q '^qr_method:' configs/dion_plus_160m.yaml; then
        sed -i 's/^qr_method:.*/qr_method: cqr/' configs/dion_plus_160m.yaml
    else
        echo 'qr_method: cqr' >> configs/dion_plus_160m.yaml
    fi
    # 3) replicate_mesh_grad_sync = true (PowerSGD-style compressed sync)
    if grep -q '^replicate_mesh_grad_sync:' configs/dion_plus_160m.yaml; then
        sed -i 's/^replicate_mesh_grad_sync:.*/replicate_mesh_grad_sync: true/' configs/dion_plus_160m.yaml
    else
        echo 'replicate_mesh_grad_sync: true' >> configs/dion_plus_160m.yaml
    fi
    # 4) mixed_precision off (paper uses FP32 with CholeskyQR2)
    if grep -q '^mixed_precision:' configs/dion_plus_160m.yaml; then
        sed -i 's/^mixed_precision:.*/mixed_precision: false/' configs/dion_plus_160m.yaml
    fi

    echo "  DION+ config created at configs/dion_plus_160m.yaml:"
    grep -E '(ortho_fraction|qr_method|replicate_mesh_grad_sync|mixed_precision)' \
        configs/dion_plus_160m.yaml | sed 's/^/    /'
fi
echo ""

# --- Run 3 seeds x 2 optimizers ---
SEEDS=(42 1337 31415)

echo "=========================================="
echo "Phase 1: 3-seed replication (v3)"
echo "=========================================="
echo "Seeds:             ${SEEDS[@]}"
echo "Optimizers:        Muon HSDP, DION+ HSDP"
echo "Sharding:          fs=2, dp=2 (HSDP)"
echo "Steps:             500 (paper's headline horizon)"
echo "device_batch_size: 8"
echo "Total batch_size:  1024 (matches paper; grad_accum auto = 1024/(8*4) = 32)"
echo "Total runs:        $((${#SEEDS[@]} * 2)) = 6"
echo "Expected/run:      ~4 hours (with --no_compile)"
echo "Expected total:    ~24 hours"
echo "Logs:              $RESULTS_DIR/"
echo ""

START_TIME=$(date +%s)
RUN_IDX=0
TOTAL_RUNS=$((${#SEEDS[@]} * 2))

for SEED in "${SEEDS[@]}"; do
    for OPT_PAIR in "muon:muon_160m" "dionplus:dion_plus_160m"; do
        OPT_NAME="${OPT_PAIR%%:*}"
        CFG_NAME="${OPT_PAIR##*:}"
        RUN_IDX=$((RUN_IDX + 1))
        RUN_NAME="${OPT_NAME}_hsdp_seed${SEED}"
        LOG_FILE="${RESULTS_DIR}/${RUN_NAME}.log"

        echo "[$(date +%H:%M:%S)] [${RUN_IDX}/${TOTAL_RUNS}] Starting ${RUN_NAME}..."

        # Run training. SEED= prefix passes env var to torchrun's children.
        if SEED=$SEED torchrun --standalone --nproc_per_node=4 train.py \
            --config "configs/${CFG_NAME}.yaml" \
            --fs_size 2 --dp_size 2 \
            --num_iterations 500 \
            --batch_size 1024 \
            --device_batch_size 8 \
            --no_wandb --no_compile \
            > "$LOG_FILE" 2>&1; then
            echo "[$(date +%H:%M:%S)] [${RUN_IDX}/${TOTAL_RUNS}] Finished ${RUN_NAME} OK."
            # Quick health check
            if grep -q "Peak memory" "$LOG_FILE"; then
                peak_mem=$(grep "Peak memory" "$LOG_FILE" | head -1)
                final_val=$(grep -oE "val_loss:[0-9.]+" "$LOG_FILE" | tail -1)
                echo "  $peak_mem | $final_val"
            fi
        else
            STATUS=$?
            echo "[$(date +%H:%M:%S)] [${RUN_IDX}/${TOTAL_RUNS}] FAILED ${RUN_NAME} (exit $STATUS)."
            echo "Last 30 lines of log:"
            tail -n 30 "$LOG_FILE"
            echo ""
            echo "Aborting Phase 1. Inspect log: $LOG_FILE"
            exit $STATUS
        fi
    done
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

echo ""
echo "=========================================="
echo "All 6 runs complete in ${HOURS}h ${MINUTES}m"
echo "=========================================="
echo "Results: $RESULTS_DIR"
echo ""
echo "Next: python $EXP_DIR/analyze_phase1.py"
