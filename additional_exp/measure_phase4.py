#!/usr/bin/env python3
"""
Phase 4: Width scaling + backend comparison for Pillar 2 hypotheses.

This phase addresses two threats to validity identified in Phase 3 (Appendix G.2):

  Threat (ii) "Width d=768": Phase 3 only tested d=768. Phase 4 adds d=2048,
    representative of 350M-scale Transformer hidden width.
  Threat (iii) "Single backend RCQR only": Phase 3 conjectured that RCQR's
    robustness outside admissibility comes from its shifted-Cholesky structure.
    Phase 4 directly compares RCQR (shifted) vs bare CQR (unshifted) under
    identical conditions.

Design matrix (full sweep):
  - 2 backends: 'rcqr' (with Tikhonov shift delta = tau * ||P||_F^2) and
                'cqr_bare' (no shift)
  - 6 shapes: 3 at d=768 (matches Phase 3) + 3 at d=2048
  - 5 seeds, T = 500 steps each
  - Total measurements: 2 * 6 * 5 * (T - 50) = 27,000

Outputs:
  phase4_trajectory_raw.json   — every step, every replica
  phase4_summary.json          — by (backend, shape) aggregates

Companion: analyze_phase4.py produces plots and the paper-ready LaTeX snippet.

CRITICAL NOTE on what is measured:
  rho_DM_dion = cosine alignment between (Polar via backend) and (NS reference).
  The NS reference is computed in fp64 to give a high-precision baseline.
  Phase 3 used fp32 NS reference, which couldn't distinguish Conjecture 1 from
  Conjecture 2. Phase 4's fp64 NS reference can: if RCQR alignment with fp64-NS
  is robust outside admissibility but bare CQR alignment with fp64-NS is not,
  Conjecture 1 (shifted-Cholesky) is confirmed.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Backends: the two QR variants we are comparing.
# ---------------------------------------------------------------------------

@torch.no_grad()
def cqr_bare(P: torch.Tensor, eps_floor: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bare Cholesky-QR with NO Tikhonov shift.

    Computes L = chol(P^T P), Q = P L^{-T}. Returns (Q, L).
    Will fail (non-PD) on ill-conditioned P --- which is the whole point of
    this baseline. Caller must handle the exception and record a 'fail' flag.

    eps_floor is added to the diagonal ONLY as a numerical-stability cushion
    that does NOT change the admissibility regime (default 0.0 = truly bare).
    """
    PtP = P.t() @ P
    if eps_floor > 0:
        PtP = PtP + eps_floor * torch.eye(PtP.shape[0], device=PtP.device, dtype=PtP.dtype)
    L = torch.linalg.cholesky(PtP)               # may raise on indefinite PtP
    Q = torch.linalg.solve_triangular(L, P.t(), upper=False).t()
    return Q, L


@torch.no_grad()
def rcqr_shifted(P: torch.Tensor, tau: float = 1e-7) -> Tuple[torch.Tensor, torch.Tensor]:
    """RCQR with shifted-Cholesky regularization, matching the repository default.

    Shift delta = tau * ||P||_F^2 makes PtP + delta*I robustly positive-definite
    even when P is severely ill-conditioned. This is the Conjecture-1 mechanism
    that Phase 3 hypothesized makes RCQR effective outside the admissibility
    regime kappa <= eps^{-1/2}.

    We omit the Haar-random sketch Omega (which doesn't affect roundoff in the
    deterministic single-rank measurement we do here; the sketch's role is
    consistency under asynchronous distributed reordering, not stability).
    """
    delta = tau * (P.norm() ** 2).item()
    PtP = P.t() @ P + delta * torch.eye(P.shape[1], device=P.device, dtype=P.dtype)
    L = torch.linalg.cholesky(PtP)
    Q = torch.linalg.solve_triangular(L, P.t(), upper=False).t()
    return Q, L


BACKENDS = {
    "rcqr": rcqr_shifted,
    "cqr_bare": cqr_bare,
}


# ---------------------------------------------------------------------------
# Newton-Schulz (Muon reference direction).
# ---------------------------------------------------------------------------

@torch.no_grad()
def newton_schulz(M: torch.Tensor, q: int = 5,
                  coeffs: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
                  eps: float = 1e-12) -> torch.Tensor:
    """Standard Muon Newton-Schulz iteration.

    Operates in the dtype of M. For the fp64 reference we cast outside.
    Returns ortho(M) approximately, ||result||_op approx 1.
    """
    u, v = M.shape
    if u > v:
        return newton_schulz(M.t(), q, coeffs, eps).t()
    X = M / (M.norm() + eps)
    a, b, c = coeffs
    for _ in range(q):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


# ---------------------------------------------------------------------------
# Synthetic Transformer-like gradient.
# ---------------------------------------------------------------------------

@torch.no_grad()
def make_gradient(m: int, n: int, *, spectrum: str, seed: int,
                  device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Random matrix with a controlled singular spectrum.

    spectrum:
      'power_law'   — sigma_i propto i^{-1} (Transformer gradients are close
                      to this; lambda_max/lambda_min approx r, mildly conditioned).
      'low_rank'    — effective rank r/4 (steep decay), used as stress test.
    """
    r = min(m, n)
    g = torch.Generator(device=device).manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(m, r, generator=g, device=device, dtype=dtype))
    V, _ = torch.linalg.qr(torch.randn(n, r, generator=g, device=device, dtype=dtype))
    if spectrum == "power_law":
        sigma = 1.0 / torch.arange(1, r + 1, device=device, dtype=dtype)
    elif spectrum == "low_rank":
        # effective rank r/4: first r/4 singular values are 1, rest decay fast
        sigma = torch.zeros(r, device=device, dtype=dtype)
        keff = max(1, r // 4)
        sigma[:keff] = 1.0
        sigma[keff:] = 1e-3 * torch.exp(-torch.arange(r - keff, device=device, dtype=dtype) / 8.0)
    else:
        raise ValueError(f"unknown spectrum: {spectrum}")
    return (U * sigma.unsqueeze(0)) @ V.t()


# ---------------------------------------------------------------------------
# Single trajectory: DION+ at alpha=1 with the specified backend.
# ---------------------------------------------------------------------------

@dataclass
class StepMeasurement:
    """One row of the trajectory table.

    We record alignment against THREE references so that downstream analysis can
    decide which one matters:
      - rho_DM_dion: cosine(D_dion, NS_fp64(M)) — high-precision Muon reference.
                     This is the *stricter* test; Phase 3 used fp32 NS instead.
      - rho_DM_dion_fp32ref: cosine(D_dion, NS_fp32(M)) — matches Phase 3 setup.
      - rho_DM_polar_fp64: cosine(D_dion, polar_fp64(P_t)) — measures the gap
                     between the backend's output and the *true* polar of P_t,
                     independent of any NS computation. This is the Conjecture-1
                     -vs-Conjecture-2 discriminator.
    """
    t: int
    kappa_P: float
    rho_DM_dion: float            # vs fp64 NS reference (strict)
    rho_DM_dion_fp32ref: float    # vs fp32 NS reference (Phase 3-compatible)
    rho_DM_polar_fp64: float      # vs fp64 true polar of P_t
    rho_polar_vs_ns_fp64: float   # sanity check: cosine(polar_fp64, NS_fp64)
    backend_failed: bool


@torch.no_grad()
def cos_frob(A: torch.Tensor, B: torch.Tensor) -> float:
    """Frobenius cosine similarity between two equal-shape matrices."""
    num = (A * B).sum().item()
    den = (A.norm() * B.norm()).item()
    return num / max(den, 1e-30)


@torch.no_grad()
def run_trajectory(m: int, n: int, *, backend: str, T: int, seed: int,
                   mu: float = 0.95, spectrum: str = "power_law",
                   device: torch.device, dtype: torch.dtype = torch.float32,
                   warm_steps: int = 50) -> list:
    """Run T DION+ steps and return per-step measurements (after warm-up)."""
    backend_fn = BACKENDS[backend]
    r = min(m, n)
    # Warm-start V_0 from gradient_0's right singular basis (avoids step-0 artifacts).
    G0 = make_gradient(m, n, spectrum=spectrum, seed=seed, device=device, dtype=dtype)
    _, _, Vh0 = torch.linalg.svd(G0, full_matrices=False)
    V = Vh0.t().contiguous()  # n x r
    M = torch.zeros(m, n, device=device, dtype=dtype)

    measurements = []
    for t in range(T):
        # Heavy-ball momentum step on a fresh gradient.
        G = make_gradient(m, n, spectrum=spectrum, seed=seed * 100003 + t,
                          device=device, dtype=dtype)
        M = mu * M + (1.0 - mu) * G

        # Compute P_t and its condition number.
        P = M @ V  # m x r
        # kappa via fp64 SVD on P_t (cheap, reliable)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            svals = torch.linalg.svdvals(P.to(torch.float64))
        kappa = (svals[0] / svals[-1].clamp(min=1e-30)).item()

        # Backend Q.
        failed = False
        try:
            Q, _ = backend_fn(P)
        except Exception:
            failed = True
            Q = None

        # fp64 polar reference (ground truth) — fp64 SVD of P_t.
        Pfp64 = P.to(torch.float64)
        Up, _, Vhp = torch.linalg.svd(Pfp64, full_matrices=False)
        Q_polar_fp64 = (Up @ Vhp).to(dtype)

        # Two Muon NS references:
        # (1) fp64 NS on M_t — high-precision baseline (Phase 4 default).
        Q_muon_ref_fp64 = newton_schulz(M.to(torch.float64), q=5).to(dtype)
        # (2) fp32 NS on M_t — matches Phase 3's measurement setup.
        Q_muon_ref_fp32 = newton_schulz(M, q=5)

        # Update direction shape: D = Q V^T (m x n).
        Vt = V.t()  # r x n  (used after backend)

        D_polar_fp64 = Q_polar_fp64 @ Vt
        D_muon_fp64 = Q_muon_ref_fp64        # NS(M_t), no V^T projection needed
        D_muon_fp32 = Q_muon_ref_fp32        # same
        # Sanity: how close is the fp64 polar of P_t (== D direction at Q=polar)
        # to fp64 NS on M_t directly? At alpha=1 this should be very close to 1
        # when V tracks the right singular subspace of M.
        rho_polar_vs_ns_fp64 = cos_frob(D_polar_fp64, D_muon_fp64)

        if not failed:
            D_dion = Q @ Vt
            rho_DM_dion_fp64 = cos_frob(D_dion, D_muon_fp64)
            rho_DM_dion_fp32 = cos_frob(D_dion, D_muon_fp32)
            rho_DM_polar_fp64 = cos_frob(D_dion, D_polar_fp64)
        else:
            rho_DM_dion_fp64 = float("nan")
            rho_DM_dion_fp32 = float("nan")
            rho_DM_polar_fp64 = float("nan")

        if t >= warm_steps:
            measurements.append(StepMeasurement(
                t=t, kappa_P=kappa,
                rho_DM_dion=rho_DM_dion_fp64,
                rho_DM_dion_fp32ref=rho_DM_dion_fp32,
                rho_DM_polar_fp64=rho_DM_polar_fp64,
                rho_polar_vs_ns_fp64=rho_polar_vs_ns_fp64,
                backend_failed=failed,
            ))

        # Refresh V_t for next step (DION+ amortized power iteration).
        if not failed:
            Vnew = (M.t() @ Q)  # n x r
            Vnew, _ = torch.linalg.qr(Vnew)  # safe re-orthogonalization
            V = Vnew
        # If backend failed, keep V (the trajectory continues; we just record nan).

    return measurements


# ---------------------------------------------------------------------------
# Driver: full sweep.
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--T", type=int, default=500)
    p.add_argument("--warm_steps", type=int, default=50)
    p.add_argument("--n_replicas", type=int, default=5)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--output_dir", type=str, default="./phase4_results")
    p.add_argument("--shapes", type=str, default="full",
                   choices=["full", "d768_only", "d2048_only", "smoke"],
                   help="full = both widths; smoke = tiny test (1 shape, T=30, 1 replica).")
    p.add_argument("--backends", type=str, default="rcqr,cqr_bare",
                   help="comma-separated subset of BACKENDS")
    args = p.parse_args()

    device = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Shape catalog.
    SHAPES_D768 = [
        ("square_768",    768, 768),
        ("mlp_3072x768",  3072, 768),
        ("mlp_768x3072",  768, 3072),
    ]
    SHAPES_D2048 = [
        ("square_2048",     2048, 2048),
        ("mlp_8192x2048",   8192, 2048),
        ("mlp_2048x8192",   2048, 8192),
    ]
    if args.shapes == "full":
        shapes = SHAPES_D768 + SHAPES_D2048
    elif args.shapes == "d768_only":
        shapes = SHAPES_D768
    elif args.shapes == "d2048_only":
        shapes = SHAPES_D2048
    else:  # smoke
        shapes = [("smoke_64", 64, 64)]
        args.T = 60
        args.warm_steps = 10
        args.n_replicas = 1

    backends = args.backends.split(",")

    print(f"[phase4] device={device}, T={args.T}, warm={args.warm_steps}, "
          f"replicas={args.n_replicas}, shapes={len(shapes)}, backends={backends}")
    print(f"[phase4] expected measurements: "
          f"{len(backends) * len(shapes) * args.n_replicas * (args.T - args.warm_steps)}")

    all_rows = []
    t_start = time.time()
    for backend in backends:
        for shape_name, m, n in shapes:
            for rep in range(args.n_replicas):
                seed = 12345 + rep
                t0 = time.time()
                try:
                    measurements = run_trajectory(
                        m, n, backend=backend, T=args.T, seed=seed,
                        warm_steps=args.warm_steps, device=device,
                    )
                except Exception as e:
                    print(f"  FAILED at backend={backend} shape={shape_name} rep={rep}: {e}")
                    continue
                dt = time.time() - t0
                ss = [r for r in measurements if not r.backend_failed
                      and math.isfinite(r.rho_DM_dion)]
                if ss:
                    kappas = np.array([r.kappa_P for r in ss])
                    rhos = np.array([r.rho_DM_dion for r in ss])
                    n_fail = sum(1 for r in measurements if r.backend_failed)
                    print(f"  {backend:9} {shape_name:18} rep={rep} "
                          f"kappa median={np.median(kappas):.2e} "
                          f"rho_DM median={np.median(rhos):.6f} "
                          f"n_fail={n_fail}/{len(measurements)} "
                          f"({dt:.1f}s)")
                else:
                    print(f"  {backend:9} {shape_name:18} rep={rep} "
                          f"ALL FAILED ({dt:.1f}s)")
                for r in measurements:
                    all_rows.append({
                        "backend": backend,
                        "shape": shape_name,
                        "m": m, "n": n,
                        "replica": rep,
                        "seed": seed,
                        **asdict(r),
                    })

    total_time = time.time() - t_start
    print(f"\n[phase4] total wall-clock: {total_time/60:.1f} min")
    print(f"[phase4] writing {len(all_rows)} rows to {out / 'phase4_trajectory_raw.json'}")
    (out / "phase4_trajectory_raw.json").write_text(json.dumps({
        "config": vars(args),
        "shapes": [s[0] for s in shapes],
        "backends": backends,
        "rows": all_rows,
    }, indent=2))

    print(f"\n[phase4] next: python analyze_phase4.py --input {out}/phase4_trajectory_raw.json")


if __name__ == "__main__":
    main()
