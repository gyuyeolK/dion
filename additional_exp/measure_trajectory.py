#!/usr/bin/env python3
"""
Phase 3 v4: rho_DM and kappa(P_t) trajectory simulation (paper-faithful)

Measures (per paper Theorem 1 hypothesis):
  rho_DM_t = <M_t, polar(D_t)> / ||M_t||_*
  where D_t is the DION+ update direction and polar(D_t) is its
  polar-normalized form (operator norm = 1).
  
  kappa(P_t) = sigma_max(P_t V_{t-1}) / sigma_min(P_t V_{t-1})
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

HOME = Path(os.path.expanduser('~'))
EXP_DIR = HOME / 'dion' / 'additional_exp'
RESULTS_DIR = EXP_DIR / 'phase3_results'

@torch.no_grad()
def cholesky_qr(P, jitter_mult=1e-7):
    G = P.T @ P
    eps = max(jitter_mult * G.diagonal().abs().mean().item(), 1e-10)
    G = G + eps * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
    L = torch.linalg.cholesky(G)
    return torch.linalg.solve_triangular(L, P.T, upper=False).T

@torch.no_grad()
def cholesky_qr2(P):
    return cholesky_qr(cholesky_qr(P))

@torch.no_grad()
def randomized_cqr(P, jitter_mult=1e-7):
    r = P.shape[1]
    Omega = torch.randn(r, r, device=P.device, dtype=P.dtype)
    Omega, _ = torch.linalg.qr(Omega)
    Y = P @ Omega
    G = Y.T @ Y
    eps = max(jitter_mult * G.diagonal().abs().mean().item(), 1e-10)
    G = G + eps * torch.eye(r, device=P.device, dtype=P.dtype)
    L = torch.linalg.cholesky(G)
    Q_sk = torch.linalg.solve_triangular(L, Y.T, upper=False).T
    return Q_sk @ Omega.T

@torch.no_grad()
def polar_oracle(P):
    U, _, Vh = torch.linalg.svd(P, full_matrices=False)
    return U @ Vh

@torch.no_grad()
def dion_plus_step(M_state, V_state, gradient, mu=0.95, backend='rcqr'):
    M_state.mul_(mu).add_(gradient)
    M = M_state
    V_prev = V_state.clone()
    P = M @ V_prev
    
    sv_P = torch.linalg.svdvals(P)
    kappa_P = (sv_P[0] / sv_P[-1].clamp(min=1e-30)).item()
    
    try:
        if backend == 'cqr': Q = cholesky_qr(P)
        elif backend == 'cqr2': Q = cholesky_qr2(P)
        elif backend == 'rcqr': Q = randomized_cqr(P)
        elif backend == 'polar': Q = polar_oracle(P)
        else: raise ValueError(backend)
    except torch._C._LinAlgError:
        Q = polar_oracle(P)
    
    Mt_Q = M.T @ Q
    col_norms = Mt_Q.norm(dim=0, keepdim=True) + 1e-30
    V_new = Mt_Q / col_norms
    V_state.copy_(V_new)
    
    D_actual = Q @ V_new.T
    
    U_M, S_M, Vh_M = torch.linalg.svd(M, full_matrices=False)
    nuclear_M = S_M.sum().item()
    
    D_polar_M = U_M @ Vh_M
    rho_muon = (M * D_polar_M).sum().item() / max(nuclear_M, 1e-30)
    
    D_polar_actual = polar_oracle(D_actual)
    rho_dion = (M * D_polar_actual).sum().item() / max(nuclear_M, 1e-30)
    
    rho_raw = (M * D_actual).sum().item() / max(nuclear_M, 1e-30)
    
    return {
        'kappa_P': kappa_P,
        'sigma_max_M': S_M[0].item(),
        'sigma_min_M': S_M[-1].item(),
        'nuclear_M': nuclear_M,
        'rho_DM_muon': rho_muon,
        'rho_DM_dion': rho_dion,
        'rho_DM_raw': rho_raw,
    }

def gen_gradient(m, n, t, dtype, device, base_seed, noise_scale=0.3):
    r = min(m, n)
    seed_lr = base_seed + (t // 50) * 7919
    g_l = torch.Generator(device=device).manual_seed(seed_lr)
    U = torch.randn(m, r, generator=g_l, device=device, dtype=dtype)
    V = torch.randn(n, r, generator=g_l, device=device, dtype=dtype)
    U, _ = torch.linalg.qr(U); V, _ = torch.linalg.qr(V)
    S = torch.tensor([1.0 / (i + 1)**0.5 for i in range(r)], device=device, dtype=dtype)
    g_n = torch.Generator(device=device).manual_seed(base_seed + 10000 + t)
    noise = noise_scale * torch.randn(m, n, generator=g_n, device=device, dtype=dtype) / (m**0.5)
    return U @ torch.diag(S) @ V.T + noise

def simulate_one(m, n, T, dtype, device, base_seed, backend='rcqr', mu=0.95, verbose=False):
    r = min(m, n)
    grad_0 = gen_gradient(m, n, 0, dtype, device, base_seed)
    _, _, Vh_0 = torch.linalg.svd(grad_0, full_matrices=False)
    V_state = Vh_0.T.clone()
    M_state = torch.zeros(m, n, device=device, dtype=dtype)
    
    measurements = []
    for t in range(T):
        grad = gen_gradient(m, n, t, dtype, device, base_seed)
        meas = dion_plus_step(M_state, V_state, grad, mu=mu, backend=backend)
        meas['t'] = t
        measurements.append(meas)
        if verbose and (t % 50 == 0 or t == T - 1):
            print(f"  step {t:3d}: kappa(P)={meas['kappa_P']:.2e}, "
                  f"rho_muon={meas['rho_DM_muon']:.4f}, rho_dion={meas['rho_DM_dion']:.4f}")
    return measurements

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--T', type=int, default=500)
    parser.add_argument('--n_replicas', type=int, default=5)
    parser.add_argument('--backend', type=str, default='rcqr')
    parser.add_argument('--mu', type=float, default=0.95)
    parser.add_argument('--dtype', type=str, default='float32')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_dir', type=str, default=str(RESULTS_DIR))
    args = parser.parse_args()
    
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("Phase 3 v4: rho_DM + kappa(P_t) trajectory")
    print("=" * 70)
    print(f"Device: {device}, Backend: {args.backend}, T: {args.T}, Replicas: {args.n_replicas}\n")
    
    test_dims = [
        ('square_768', 768, 768),
        ('mlp_3072x768', 3072, 768),
        ('mlp_768x3072', 768, 3072),
    ]
    
    all_results = []
    for dim_name, m, n in test_dims:
        for rep in range(args.n_replicas):
            base_seed = 1000 * rep + (hash(dim_name) % 1000)
            print(f"--- {dim_name} ({m} x {n}), replica {rep+1}/{args.n_replicas} (seed={base_seed}) ---")
            t0 = time.time()
            traj = simulate_one(m, n, args.T, dtype, device, base_seed,
                                backend=args.backend, mu=args.mu, verbose=(rep == 0))
            elapsed = time.time() - t0
            print(f"  Done in {elapsed:.1f}s")
            
            warm = min(50, args.T // 2)
            kappa_ss = [meas['kappa_P'] for meas in traj[warm:]]
            rho_dion_ss = [meas['rho_DM_dion'] for meas in traj[warm:]]
            rho_muon_ss = [meas['rho_DM_muon'] for meas in traj[warm:]]
            
            print(f"  steady-state (t>={warm}):")
            print(f"    kappa(P_t):       median {np.median(kappa_ss):.2e}, max {np.max(kappa_ss):.2e}")
            print(f"    rho_DM_muon (~1): median {np.median(rho_muon_ss):.4f}")
            print(f"    rho_DM_dion:      median {np.median(rho_dion_ss):.4f}, min {np.min(rho_dion_ss):.4f}")
            print()
            
            all_results.append({
                'dim_name': dim_name, 'm': m, 'n': n,
                'replica': rep, 'base_seed': base_seed,
                'trajectory': traj,
            })
    
    out_json = output_dir / 'phase3_trajectory_raw.json'
    out_json.write_text(json.dumps({
        'config': vars(args),
        'test_dims': test_dims,
        'results': all_results,
    }, indent=2))
    print(f"Saved: {out_json}\nNext: python analyze_trajectory.py")

if __name__ == '__main__':
    main()
