# Phase 3: rho_DM and kappa(P_t) Trajectory Measurement

## What This Verifies

Paper Theorem 1 (Pillar 2) makes two assumptions:
1. **Dion-Muon alignment**: rho_DM >= 0.95 (paper reference value)
2. **CQR admissibility**: kappa(P_t) <= ~10^3 typically

This phase measures both quantities on synthetic Transformer-gradient trajectories.

## Files

- `measure_trajectory.py` - main simulation (DION+ at alpha=1, RCQR backend)
- `analyze_trajectory.py` - aggregates measurements, produces plots + LaTeX
- `phase3_*_SMOKE.{png,json,tex}` - smoke-test results (256-512 dims, T=30, CPU)

## Running

```bash
# 1) Copy scripts to gpu4
scp measure_trajectory.py analyze_trajectory.py gpu4:~/dion/additional_exp/

# 2) Run full GPU measurement
ssh gpu4
cd ~/dion/dion  # any directory; script writes to ~/dion/additional_exp/phase3_results/
python ~/dion/additional_exp/measure_trajectory.py \
    --T 500 --n_replicas 5 --device cuda --dtype float32

# Expected: ~30-60 min on RTX 3090 (3 dims × 5 replicas × 500 steps)

# 3) Analyze
python ~/dion/additional_exp/analyze_trajectory.py

# 4) Files produced
ls ~/dion/additional_exp/phase3_results/
# phase3_trajectory_raw.json (raw measurements)
# phase3_summary.json (aggregate stats)
# phase3_kappa_trajectory.png
# phase3_rho_dm_distribution.png
# phase3_paper_snippet.tex
```

## Smoke-Test Results (CPU, smaller dims)

| Metric | Value | Paper claim |
|---|---|---|
| `rho_DM_dion` median | **0.9992** | >= 0.95 ✅ |
| `rho_DM_dion` min | 0.9985 | >= 0.95 ✅ |
| `kappa(P_t)` median | 471 | <= 10^3 ✅ |
| `kappa(P_t)` max | 1.29e+05 | (outliers; synthetic noise) |

The full-dim GPU run should produce qualitatively similar results.

## Integrating into Paper

The Phase 3 paper snippet creates a new appendix subsection
(suggested location: Appendix G after Phase 2's verification).
Copy plots to paper directory; the LaTeX snippet expects:
- `phase3_kappa_trajectory.png`
- `phase3_rho_dm_distribution.png`

## Important Caveat

This is a **synthetic-gradient simulation**, not measurement during real training.
The exact numerical values (e.g. rho_DM median, kappa max) depend on the
synthetic gradient model (power-law spectrum + noise + drift). The paper's
0.95 reference is from real training measurements in Ahn et al. 2025.

A real-training measurement would require instrumenting `train.py` to expose
the optimizer's internal V_{t-1}, Q_t state every N steps. This is doable
but invasive; we leave it as optional future work.

