#!/usr/bin/env python3
"""
Phase 2 v3: Pillar 1 numerical verification — CQR step isolation

v3 fix: instead of measuring the full update direction || D_DION+ - D_polar(M) ||
(which is dominated by FP32 SVD floor in V_t update), we isolate the CQR step
and measure only:

    || Q_{CQR2}(P) - Q_{polar}(P) ||_F

where P = M @ V_warm. This is EXACTLY what paper's Stage 1 lemma bounds:
    || Q_tilde - Q_ideal(P) ||_F <= eta_CQR2 <= c_SW^(2) * eps_mach     [CQR2]
    || Q_tilde - Q_ideal(P) ||_F <= c_SW * kappa(P)^2 * eps_mach        [CQR1]

This measurement is NOT affected by V_t update FP32 noise and directly verifies
the paper's predicted bounds.

Usage:
    python ~/dion/additional_exp/verify_pillar1.py --n_samples 100 --device cuda
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import numpy as np

HOME = Path(os.path.expanduser('~'))
EXP_DIR = HOME / 'dion' / 'additional_exp'
RESULTS_DIR = EXP_DIR / 'phase2_results'

# -----------------------------------------------------------------------------
# Backends
# -----------------------------------------------------------------------------

@torch.no_grad()
def polar_factor_svd(P: torch.Tensor) -> torch.Tensor:
    """Exact polar factor via SVD. P (m x r) -> Q (m x r) = U V^T."""
    U, _, Vh = torch.linalg.svd(P, full_matrices=False)
    return U @ Vh

@torch.no_grad()
def polar_factor_svd_fp64(P: torch.Tensor) -> torch.Tensor:
    """Reference polar via FP64 SVD (for accurate ground truth)."""
    P64 = P.double()
    U, _, Vh = torch.linalg.svd(P64, full_matrices=False)
    return (U @ Vh).to(P.dtype)

@torch.no_grad()
def cholesky_qr(P: torch.Tensor) -> torch.Tensor:
    """Single CQR pass: kappa^2-dependent error."""
    G = P.T @ P
    eps = 1e-12 * G.diagonal().abs().mean().clamp(min=1.0)
    G = G + eps * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
    L = torch.linalg.cholesky(G)
    return torch.linalg.solve_triangular(L, P.T, upper=False).T

@torch.no_grad()
def cholesky_qr2(P: torch.Tensor) -> torch.Tensor:
    """CholeskyQR2: kappa-independent error."""
    return cholesky_qr(cholesky_qr(P))

# -----------------------------------------------------------------------------
# Test case generation
# -----------------------------------------------------------------------------

def gen_momentum(m, n, kind, dtype, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    r = min(m, n)
    if kind == 'gaussian':
        return torch.randn(m, n, generator=g, device=device, dtype=dtype) / (m**0.5)
    elif kind == 'lowrank+noise':
        U = torch.randn(m, r, generator=g, device=device, dtype=dtype)
        V = torch.randn(n, r, generator=g, device=device, dtype=dtype)
        U, _ = torch.linalg.qr(U); V, _ = torch.linalg.qr(V)
        S = torch.tensor([1.0 / (i + 1)**0.5 for i in range(r)], device=device, dtype=dtype)
        M = U @ torch.diag(S) @ V.T
        return M + 0.05 * torch.randn(m, n, generator=g, device=device, dtype=dtype) / (m**0.5)
    elif kind == 'power_law':
        U = torch.randn(m, r, generator=g, device=device, dtype=dtype)
        V = torch.randn(n, r, generator=g, device=device, dtype=dtype)
        U, _ = torch.linalg.qr(U); V, _ = torch.linalg.qr(V)
        S = torch.tensor([1.0 / (i + 1) for i in range(r)], device=device, dtype=dtype)
        return U @ torch.diag(S) @ V.T
    else:
        raise ValueError(kind)

@torch.no_grad()
def converged_V(M: torch.Tensor) -> torch.Tensor:
    """V_{t-1} warm-start: right singular basis of M."""
    _, _, Vh = torch.linalg.svd(M, full_matrices=False)
    return Vh.T  # n x r_D

# -----------------------------------------------------------------------------
# Core measurement: CQR step isolated
# -----------------------------------------------------------------------------

@torch.no_grad()
def run_trial(m, n, dtype, device, seed, momentum_kind):
    """One trial: isolate the CQR step and measure ||Q_CQR - Q_polar||_F.

    Pipeline:
      1. Generate M_t with realistic spectrum.
      2. Compute warm-started V_{t-1} = right singular basis of M.
      3. Form P_t = M @ V_{t-1}.
      4. Compute Q via {CQR1, CQR2, FP32 polar, FP64 polar reference}.
      5. Measure pairwise ||Q_A - Q_B||_F.

    The KEY measurement is ||Q_CQR - Q_polar_FP64||_F: this is independent of
    the V_t update step's FP32 floor.
    """
    M = gen_momentum(m, n, momentum_kind, dtype, device, seed)
    V_prev = converged_V(M)
    P = M @ V_prev  # m x r_D
    
    # Compute Q via four methods
    Q_cqr1 = cholesky_qr(P)
    Q_cqr2 = cholesky_qr2(P)
    Q_polar_fp32 = polar_factor_svd(P)
    Q_polar_fp64 = polar_factor_svd_fp64(P)
    
    # Reference: FP64 polar is the ground truth
    # CQR errors:
    diff_cqr1_vs_fp64 = (Q_cqr1 - Q_polar_fp64).norm().item()
    diff_cqr2_vs_fp64 = (Q_cqr2 - Q_polar_fp64).norm().item()
    diff_polar_fp32_vs_fp64 = (Q_polar_fp32 - Q_polar_fp64).norm().item()
    # CQR2 vs CQR1: should show CQR2 << CQR1 if kappa^2 dominant
    diff_cqr2_vs_cqr1 = (Q_cqr2 - Q_cqr1).norm().item()
    
    # Condition number of P
    sv = torch.linalg.svdvals(P)
    kappa_P = (sv[0] / sv[-1].clamp(min=1e-30)).item()
    
    # Orthogonality check
    r = Q_cqr2.shape[1]
    I = torch.eye(r, device=device, dtype=dtype)
    orth_err_cqr1 = (Q_cqr1.T @ Q_cqr1 - I).norm().item()
    orth_err_cqr2 = (Q_cqr2.T @ Q_cqr2 - I).norm().item()
    
    # Predicted bounds
    eps_mach = float(torch.finfo(dtype).eps)
    pred_eta_cqr1 = 10.0 * (kappa_P ** 2) * eps_mach   # c_SW * kappa^2 * eps_mach
    pred_eta_cqr2 = 10.0 * eps_mach                     # c_SW * eps_mach (kappa-independent)
    
    return dict(
        diff_cqr1_vs_fp64=diff_cqr1_vs_fp64,
        diff_cqr2_vs_fp64=diff_cqr2_vs_fp64,
        diff_polar_fp32_vs_fp64=diff_polar_fp32_vs_fp64,
        diff_cqr2_vs_cqr1=diff_cqr2_vs_cqr1,
        kappa_P=kappa_P,
        orth_err_cqr1=orth_err_cqr1,
        orth_err_cqr2=orth_err_cqr2,
        pred_eta_cqr1=pred_eta_cqr1,
        pred_eta_cqr2=pred_eta_cqr2,
        eps_mach=eps_mach,
        # Also include bound checks
        cqr1_within_bound=int(diff_cqr1_vs_fp64 <= pred_eta_cqr1),
        cqr2_within_bound=int(diff_cqr2_vs_fp64 <= 100.0 * pred_eta_cqr2),  # 100x slack for FP32 SVD noise
        # Norm reference
        Q_norm=Q_polar_fp64.norm().item(),
    )

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_samples', type=int, default=30)
    parser.add_argument('--dtype', type=str, default='float32', choices=['float32', 'float64'])
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_dir', type=str, default=str(RESULTS_DIR))
    args = parser.parse_args()
    
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("Phase 2 v3: Pillar 1 verification — CQR STEP ISOLATION")
    print("=" * 70)
    print(f"Device:  {device}")
    print(f"Dtype:   {dtype}")
    print(f"Samples: {args.n_samples} per dim/kind")
    print(f"Output:  {output_dir}")
    print()
    print("KEY measurement: ||Q_CQR(P) - Q_polar_FP64(P)||_F")
    print("  (P = M @ V_warm; isolates CQR roundoff from V_t update FP32 floor)")
    print()
    
    test_dims = [
        ('square_768', 768, 768),
        ('mlp_3072x768', 3072, 768),
        ('mlp_768x3072', 768, 3072),
    ]
    momentum_kinds = ['lowrank+noise', 'power_law']
    
    results = []
    for dim_name, m, n in test_dims:
        for kind in momentum_kinds:
            print(f"--- {dim_name} ({m} x {n}), {kind} ---")
            t0 = time.time()
            trials = []
            for i in range(args.n_samples):
                seed = 1000 * i + (hash(dim_name + kind) % 1000)
                try:
                    res = run_trial(m, n, dtype, device, seed, kind)
                    res['trial'] = i; res['seed'] = seed
                    trials.append(res)
                except Exception as e:
                    print(f"  Trial {i} failed: {e}")
            elapsed = time.time() - t0
            
            if trials:
                d_cqr1 = [t['diff_cqr1_vs_fp64'] for t in trials]
                d_cqr2 = [t['diff_cqr2_vs_fp64'] for t in trials]
                d_polar = [t['diff_polar_fp32_vs_fp64'] for t in trials]
                kappas = [t['kappa_P'] for t in trials]
                cqr1_ok = sum(t['cqr1_within_bound'] for t in trials) / len(trials)
                
                print(f"  Done in {elapsed:.1f}s")
                print(f"  ||Q_CQR1 - Q_FP64||_F:        median {np.median(d_cqr1):.2e}, max {np.max(d_cqr1):.2e}")
                print(f"  ||Q_CQR2 - Q_FP64||_F:        median {np.median(d_cqr2):.2e}, max {np.max(d_cqr2):.2e}")
                print(f"  ||Q_polar_FP32 - Q_FP64||_F:  median {np.median(d_polar):.2e}  <- FP32 baseline")
                print(f"  Improvement CQR2 vs CQR1:     {np.median(d_cqr1)/max(np.median(d_cqr2),1e-30):.2f}x")
                print(f"  CQR1 within predicted bound:  {cqr1_ok*100:.1f}%")
                print(f"  kappa(P): median {np.median(kappas):.2e}, max {np.max(kappas):.2e}")
                print()
            
            results.append({
                'dim_name': dim_name, 'm': m, 'n': n,
                'momentum_kind': kind, 'n_samples': len(trials),
                'trials': trials,
            })
    
    out_json = output_dir / 'phase2_pillar1_raw.json'
    out_json.write_text(json.dumps(dict(
        config=dict(
            n_samples_per_dim=args.n_samples,
            dtype=args.dtype, device=args.device,
            test_dims=test_dims, momentum_kinds=momentum_kinds,
            measurement="||Q_CQR(P) - Q_polar_FP64(P)||_F where P = M @ V_warm",
            note="v3 isolates CQR step from V_t update FP32 floor",
        ),
        results=results,
    ), indent=2))
    print(f"Saved: {out_json}")
    print(f"\nNext: python {EXP_DIR / 'analyze_pillar1.py'}")

if __name__ == '__main__':
    main()
