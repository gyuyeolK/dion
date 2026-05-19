# End-to-End NanoGPT Training with EF21-PowerSGD

This guide reproduces the end-to-end loss comparison promised in Appendix H.7
(threat-to-validity #vi): training NanoGPT 124M with three optimizers and
measuring the val_loss, step-time, and peak-memory trade-off.

## Files

- `ef21_powersgd_optimizer.py` — PyTorch implementation of Muon, EF21-Muon, and EF21-PowerSGD optimizers
- `train_nanogpt.py` — minimal NanoGPT trainer with instrumentation
- `compare_runs.py` — analysis script that produces the comparison table

## Setup

```bash
# Python 3.10+ recommended
pip install torch>=2.1.0   # any recent PyTorch with scaled_dot_product_attention

# Optional, for prettier plotting of the comparison results:
pip install matplotlib pandas
```

Required hardware: at least one CUDA GPU with >= 16 GB memory (RTX 3090 / 4090 /
A100 all work). The compressed-sync benefit only manifests in distributed
training; for a single-GPU sanity check the script still runs and reports
per-step memory and time, but the all-reduce path is a no-op.

## Single-GPU runs (sanity check)

These verify that all four optimizers train without diverging and give a rough
comparison of step time and memory. Network communication is not exercised here.

```bash
# Baseline 1: AdamW
python train_nanogpt.py --optimizer=adamw --steps=200 --out=results/adamw.json

# Baseline 2: Muon (uncompressed)
python train_nanogpt.py --optimizer=muon --steps=200 --out=results/muon.json

# EF21-Muon (full-precision error feedback, no compression)
# Should be very close to Muon since the compressor is identity.
python train_nanogpt.py --optimizer=ef21_muon --steps=200 --out=results/ef21_muon.json

# EF21-PowerSGD (compressed all-reduce, rank 16)
python train_nanogpt.py --optimizer=ef21_powersgd --powersgd_rank=16 --steps=200 \
    --out=results/ef21_powersgd_r16.json

# Rank sweep (recommended to find the right tradeoff for your spectrum)
for r in 4 8 16 32 64; do
  python train_nanogpt.py --optimizer=ef21_powersgd --powersgd_rank=$r --steps=200 \
      --out=results/ef21_powersgd_r${r}.json
done
```

Each run takes 5–20 minutes on an RTX 3090 (124M model, 200 steps, batch 8,
sequence 512). Adjust `--batch_size` and `--block_size` to fit your GPU memory.

## Multi-GPU runs (compressed-sync comparison)

This is the regime where EF21-PowerSGD's communication savings actually
materialize. On 4 GPUs with NCCL:

```bash
# Muon HSDP baseline (uncompressed gradient all-reduce)
torchrun --nproc_per_node=4 train_nanogpt.py \
    --optimizer=muon --steps=500 --batch_size=8 \
    --out=results/muon_4gpu.json

# EF21-PowerSGD (compressed all-reduce; the algorithm Theorem H.3 analyzes)
torchrun --nproc_per_node=4 train_nanogpt.py \
    --optimizer=ef21_powersgd --powersgd_rank=16 --steps=500 --batch_size=8 \
    --out=results/ef21_powersgd_r16_4gpu.json
```

For a Pareto-front sweep across PowerSGD ranks:
```bash
for r in 4 8 16 32; do
  torchrun --nproc_per_node=4 train_nanogpt.py \
      --optimizer=ef21_powersgd --powersgd_rank=$r --steps=500 \
      --out=results/ef21_psgd_4gpu_r${r}.json
done
```

The step-time comparison between `muon_4gpu.json` and `ef21_powersgd_r16_4gpu.json`
is the one Appendix H's "5.9% step-time gain vs 7% memory cost" estimate refers to.
Your measurements may differ depending on interconnect (NVLink/InfiniBand/PCIe).

## Comparing runs

The `compare_runs.py` script (provided separately) reads the JSON outputs and
produces a comparison table:

```bash
python compare_runs.py results/*.json
```

Output columns are:
- `final_loss` — average train_loss over the last 50 steps
- `avg_step_ms` — average step time (last 50 steps)
- `peak_mem_mb` — peak GPU memory over the whole run
- `loss_delta` — final_loss minus baseline (Muon)
- `time_delta_pct` — avg_step_ms relative to baseline

## Expected results

Based on the analysis in Appendix H, on a 4-GPU PCIe setup with the
configuration above, we expect:

| Optimizer            | val_loss | step_ms | peak_mem | Notes |
|----------------------|----------|---------|----------|-------|
| AdamW                | ~4.0     | ~150    | ~10 GB   | Standard baseline |
| Muon                 | ~3.9     | ~180    | ~9 GB    | Better loss, slower per step on PCIe due to all_reduce |
| EF21-Muon (r=∞)      | ~3.91    | ~180    | ~10 GB   | Same as Muon + EF21 buffer; baseline for the EF21 buffer cost |
| EF21-PowerSGD (r=16) | ~3.92    | **~140**| ~10 GB   | Faster than Muon, slight loss penalty |

The Pareto-attractive case for EF21-PowerSGD is when:
- DP-communication is non-negligible (PCIe rather than NVLink; high world size)
- The extra ~7% memory for the EF21 buffer fits
- A loss penalty of ~0.01–0.02 is acceptable

The non-Pareto-attractive case (which is the honest empirical lesson):
- NVLink-class interconnect where Muon's all_reduce is already fast
- Memory-tight (the EF21 buffer cost dominates)
- The 0.01–0.02 loss penalty is unacceptable

## How this verifies Appendix H

The end-to-end measurement closes the loop on the analysis:

1. **Theorem H.3 / H.3'** says EF21-PowerSGD converges at $O(1/K)$ deterministic
   rate, with prefactor $4/((\rho_\text{DM} - \eta^*)(1 - \tilde\varepsilon^*)^2)$.
   The val_loss measurement directly tests this: the final loss should be
   within $\sim 0.01$ of Muon's, after the same number of steps.

2. **Threat #iii (EF21 buffer memory cost)** is tested by `peak_mem_mb`: if
   EF21-PowerSGD's peak memory exceeds Muon's by ~7%, the threat is confirmed.

3. **Section H.4.5 (rate-prefactor implication)** predicts ~6% step-time gain
   on rectangular shapes and worse on attention. The `avg_step_ms` measurement
   tests this directly. Layer-wise mitigation (running attention uncompressed)
   is left as a follow-up; the current optimizer applies the same compression
   to all 2D parameters.

## What this does NOT cover

- Real-data training (FineWeb, etc.): we use synthetic random tokens for
  reproducibility. To run on real data, override `SyntheticDataset.get_batch()`
  to read from a tokenized FineWeb shard.
- Hyperparameter tuning: the LRs in `train_nanogpt.py` are reasonable defaults
  but not optimized for the model size; a small LR sweep is recommended before
  reporting any cross-optimizer comparison.
- The full Dion+ algorithm: we implement the EF21-PowerSGD analyzed in
  Appendix H, which is a subset of Dion+. For the full Dion+ comparison run
  the official `microsoft/dion` repository.

## Citation

If you use this code in published work, please cite the Dion+ paper and the
EF21-Muon paper:

```
@inproceedings{dionplus2026,
  title={Dion+: ...},
  author={...},
  booktitle={ICLR},
  year={2026}
}

@article{gruntkowska2025error,
  title={Error Feedback for Muon and Friends},
  author={Gruntkowska, Kaja and Gaponov, Alexander and Tovmasyan, Zhirayr and Richtárik, Peter},
  journal={arXiv:2510.00643},
  year={2025}
}
```
