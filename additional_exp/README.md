# Phase 4: Real-training scale + horizon generalization

Two sub-phases, both real LM training runs on gpu4 (4×RTX 3090 HSDP).

| Phase | What | Setup | Time | Addresses |
|---|---|---|---|---|
| **4a** | T=2000 long horizon | 162M, single seed=42 | ~16h | Paper L3 (short horizon) |
| **4b** | 350M scale | n_layer=24, n_head=16, d_model=1024, T=500 | ~7h | Paper L1 (scale) |

These are different from the simulation-based Phase 4 ("width scaling +
backend comparison"). The two are independent and can be done in any order.

## Files

```
phase4_realtraining/
├── phase4a_long_horizon.sh   # T=2000 runner (resume-aware)
├── phase4b_350m.sh           # 350M runner (auto-generates configs, OOM-aware)
├── analyze_phase4.py         # log parser -> phase4_summary_*.json
└── README.md                 # this file
```

All three scripts assume the layout used in Phase 1:
- DION repo at `~/dion/dion/`
- Experiment dir at `~/dion/additional_exp/`
- Existing configs `configs/muon_160m.yaml`, `configs/dion_plus_160m.yaml`
- `train.py` patched for seed control (Phase 1 patch)

## Deploy to gpu4

```bash
scp phase4a_long_horizon.sh phase4b_350m.sh analyze_phase4.py \
    gpu4:~/dion/additional_exp/
ssh gpu4
chmod +x ~/dion/additional_exp/phase4{a_long_horizon,b_350m}.sh
```

## Pre-flight (run once, on gpu4)

```bash
ssh gpu4
cd ~/dion/dion

# 1) DION+ config has qr_method=rcqr (set during Phase 1)
grep -c "^qr_method:" configs/dion_plus_160m.yaml   # -> 1
grep "^qr_method:" configs/dion_plus_160m.yaml      # -> qr_method: rcqr

# 2) Seed patch present in train.py
grep -q "phase1 patch" train.py && echo "OK: seed patch present"

# 3) GPUs free
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
ps aux | grep -E "torchrun|phase" | grep -v grep
```

## Recommended order: 4a first (night), 4b later (day, OOM risk)

### Phase 4a (T=2000, ~16h, no OOM risk) — night time

```bash
tmux new -s phase4a
bash ~/dion/additional_exp/phase4a_long_horizon.sh
# Ctrl+B, D to detach

# Next morning
tmux attach -t phase4a
grep "Peak memory" ~/dion/additional_exp/phase4a_results/*.log

python ~/dion/additional_exp/analyze_phase4.py --variant long_horizon
cat ~/dion/additional_exp/phase4a_results/phase4_summary_T2000.json
```

Both scripts are **resume-aware**: if killed mid-run, just re-launch and any
log file with "Peak memory consumption" is treated as complete and skipped.

### Phase 4b (350M, ~7h, OOM risk) — day time

The 350M config is auto-generated from `configs/{muon,dion_plus}_160m.yaml`
on first invocation. After first run:
```
configs/muon_350m.yaml       # n_layer=24, n_head=16, model_dim=1024, dbs=4
configs/dion_plus_350m.yaml  # same + qr_method=rcqr inherited from 160m
```

**OOM smoke test first** (20 steps, ~5 min):
```bash
cd ~/dion/dion
# Trigger config generation only
bash ~/dion/additional_exp/phase4b_350m.sh 2>/dev/null &
sleep 3 && kill $! 2>/dev/null

# Watch memory during a 20-step test
SEED=42 torchrun --standalone --nproc_per_node=4 train.py \
    --config configs/muon_350m.yaml \
    --fs_size 2 --dp_size 2 \
    --num_iterations 20 \
    --batch_size 1024 --device_batch_size 4 \
    --no_wandb --no_compile 2>&1 | tee /tmp/350m_oom_test.log &
# In another terminal:
watch -n 2 'nvidia-smi --query-gpu=memory.used --format=csv,noheader'
```

If memory crosses ~22 GiB during the test → drop batch:
```bash
sed -i 's/^device_batch_size: 4/device_batch_size: 2/' \
    configs/muon_350m.yaml configs/dion_plus_350m.yaml
# Step time doubles -> ~14h instead of 7h
```

If OK, run for real:
```bash
tmux new -s phase4b
bash ~/dion/additional_exp/phase4b_350m.sh

# When done
python ~/dion/additional_exp/analyze_phase4.py --variant 350M
cat ~/dion/additional_exp/phase4b_results/phase4_summary_350M.json
```

## What `analyze_phase4.py` reports

For each (seed) pair of (muon, dionplus) logs in the results dir, it writes
`phase4_summary_{T2000,350M}.json` with:

- `final_val_loss` (each optimizer)
- `median_step_ms` (each, skipping first 5% as warm-up)
- `peak_mem_mib` (each)
- `delta_val_loss_dionplus_minus_muon` — positive small = DION+ within noise
- `delta_step_ms_muon_minus_dionplus` — positive = DION+ faster
- `step_speedup_pct` — relative speedup (Phase 1 baseline ≈ +5-13%)
- `delta_peak_mem_mib_muon_minus_dionplus` — positive = DION+ uses less memory

It also prints these to stdout for quick eyeballing.

## Expected results (preregistered)

### Phase 4a (T=2000)
- Δval_loss ≈ +0.01 to +0.02 (Phase 1 magnitude, anchored by Pillar 1 identity)
- Δstep_time ≈ +1500 to +2500 ms (DION+ faster ~10-14%)
- Δpeak_mem ≈ +191 MiB exactly (deterministic across T, identical to Phase 1)

If results match → L3 (short horizon) is closed.

### Phase 4b (350M, d_model=1024)
- Still in the d_model ≤ 2000 regime where α=1 is the paper's recommendation
- Δval_loss ≈ +0.01 to +0.03 (slightly more uncertain due to bigger model)
- Δstep_time: DION+ likely **more** advantaged (more params → more comm → bigger compressed-sync win)
- Δpeak_mem: larger absolute gap (300-500 MiB, since rank-rD factor is bigger)

If results match → L1 (scale) is closed within the regime the paper claims.

## After both phases (or one)

Open a **new chat** with the message in `~/dion/additional_exp/PHASE4_INTEGRATION_PROMPT.md`
(see attached or in your previous notes), attach:
- `paper_FINAL_v2/*` (current 57-page paper)
- `phase4_summary_T2000.json` and/or `phase4_summary_350M.json`
- Last ~50 lines of each log file (sanity check)

Claude will write the new Appendix E.3 (long horizon) and/or E.4 (350M scale)
and update Section 6 limitations accordingly.
