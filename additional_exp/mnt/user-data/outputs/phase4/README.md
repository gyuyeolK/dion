# Phase 4: Long Horizon (T=2000) + Larger Model (350M)

## What This Addresses

Phase 4 directly addresses two of the paper's stated limitations:
- **L1 (scale)**: paper measures at 162M; we extend to 350M
- **L3 (short horizon)**: paper measures at T=500; we extend to T=2000

## Files

- `phase4a_long_horizon.sh` — 162M, T=2000, Muon vs DION+ HSDP, single seed
- `phase4b_350m.sh` — 350M, T=500, Muon vs DION+ HSDP, single seed
- `analyze_phase4.py` — log parser + summary stats

## Prerequisites

- Phase 1 v4 script must have been run (so train.py is patched, configs/dion_plus_160m.yaml exists with qr_method=rcqr)
- ~24h compute budget per phase

## Running Phase 4a (Long Horizon)

```bash
# Copy scripts to gpu4 if not there
scp phase4a_long_horizon.sh analyze_phase4.py gpu4:~/dion/additional_exp/
chmod +x ~/dion/additional_exp/phase4a_long_horizon.sh

# Run in tmux (will take ~16h)
tmux new -s phase4a
bash ~/dion/additional_exp/phase4a_long_horizon.sh
# Ctrl-B D to detach

# Analyze when done
python ~/dion/additional_exp/analyze_phase4.py --variant long_horizon
```

## Running Phase 4b (350M)

```bash
# Run in tmux (~7h)
tmux new -s phase4b
bash ~/dion/additional_exp/phase4b_350m.sh

# If OOM: edit configs/{muon,dion_plus}_350m.yaml, set device_batch_size to 2
# Then re-run

# Analyze
python ~/dion/additional_exp/analyze_phase4.py --variant 350M
```

## Expected Results

### Phase 4a (T=2000)

If Phase 1's practical Pareto dominance holds at the longer horizon, we expect:
- Δval_loss similar magnitude (~+0.01 to +0.02, statistically detectable but small)
- Δstep_time similar relative (-13 to -17% in favor of DION+)
- Δpeak_mem similar absolute (-191 MiB in favor of DION+)

Loss values at T=2000 should drop to ~2.8-3.2 range (vs ~3.87 at T=500).

### Phase 4b (350M)

At 350M (d_model=1024), still within paper's d_model <= 2000 regime where
alpha=1 is recommended. We expect qualitatively similar Pareto dominance.

If d_model > 2000 (we don't go there), paper's recommendation reverses and
alpha < 1 would dominate.

## Integrating Results into Paper

Both phases address specific limitations. Suggested paper updates:

**Phase 4a (if it confirms Pareto)**:
- Section 6 L3 (Short horizon): replace "we hope this holds at longer T" with
  "we verified this holds at T=2000; see Appendix E.3"
- New Appendix E.3 (Long horizon replication)

**Phase 4b (if it confirms Pareto)**:
- Section 6 L1 (Scale): "162M is below the regime that motivated DION's
  low-rank story; at 350M (still d_model <= 2000) the practical Pareto
  dominance persists; see Appendix E.4"
- New Appendix E.4 (350M replication)
