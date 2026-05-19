"""
ef21_powersgd_optimizer.py
==========================

PyTorch implementation of EF21-PowerSGD for distributed Muon-style optimization.
Implements the algorithm analyzed in Appendix H of the Dion+ paper.

Three optimizers are provided for comparison:
  - MuonOptimizer:        Plain Muon (uncompressed sync, baseline)
  - EF21MuonOptimizer:    Muon with full-precision error feedback (no compression)
                          --- this is the EF21-Muon of Gruntkowska et al. 2025
  - EF21PowerSGDOptimizer: Muon with PowerSGD-compressed sync + error feedback
                          --- this is the algorithm Theorem H.3 / H.3' analyzes

All three operate on 2D weight matrices (typical Transformer linear layers); other
parameters (LayerNorms, embeddings, biases) are intended to be handled by AdamW
following the Muon paper's standard setup.

Distributed implementation: each optimizer expects to run inside a torch.distributed
process group with NCCL backend. The compressed sync path uses one all_reduce per
PowerSGD factor (small) rather than one all_reduce per gradient (large).

Reference: This is a faithful reimplementation of the algorithm; for production use
the official microsoft/dion repository is recommended.
"""

import math
from typing import Optional, Iterable

import torch
import torch.distributed as dist


# ---------- Newton-Schulz polar factor (Muon's core) -----------------------------

@torch.no_grad()
def newton_schulz(G: torch.Tensor, n_iter: int = 5) -> torch.Tensor:
    """
    Approximate the polar factor of G via Keller Jordan's Newton-Schulz iteration.
    Matches the formulation in the Muon paper. G can be a 2D matrix; returns a
    matrix of the same shape with spectral norm <= 1 and approximating
    U V^T where G = U Sigma V^T.
    """
    assert G.dim() == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    eps = 1e-30
    X = G.to(torch.float32)
    X = X / (X.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    for _ in range(n_iter):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(G.dtype)


# ---------- PowerSGD compression -----------------------------------------------

@torch.no_grad()
def cholesky_qr(P: torch.Tensor) -> torch.Tensor:
    """
    Cholesky-QR2 orthonormalization of the columns of P (m x r, m >= r).
    Returns Q (m x r) with orthonormal columns.
    """
    def _pass(M):
        MtM = M.t() @ M
        r = MtM.size(0)
        # Try plain Cholesky; fall back to shifted on failure
        for shift_factor in [0.0, 1e-10, 1e-7, 1e-4, 1e-1]:
            try:
                if shift_factor > 0:
                    scale = MtM.diagonal().abs().max().item()
                    MtM_try = MtM + shift_factor * scale * torch.eye(r, device=MtM.device, dtype=MtM.dtype)
                else:
                    MtM_try = MtM
                L = torch.linalg.cholesky(MtM_try)
                return torch.linalg.solve_triangular(L, M.t(), upper=False).t()
            except torch._C._LinAlgError:
                continue
        # Last resort
        Q, _ = torch.linalg.qr(M)
        return Q
    Q = _pass(P)
    Q = _pass(Q)  # CQR2 for backward stability
    return Q


@torch.no_grad()
def powersgd_compress(M: torch.Tensor, V_prev: torch.Tensor):
    """
    One PowerSGD compression step.

    Inputs:
        M       : m x n matrix to compress
        V_prev  : n x r warm-started right factor with orthonormal columns

    Returns:
        recon   : m x n reconstruction = M @ V_new @ V_new^T (a rank-r projection)
        V_new   : n x r updated orthonormal right factor for next iteration
        P_sync  : m x r matrix to all-reduce across workers (the compressed payload)
    """
    # Step 1: project onto V_prev's column space
    P = M @ V_prev                       # m x r  <-- this is what gets all-reduced
    # In a distributed setting, P_sync is averaged across workers before proceeding
    P_sync = P  # caller is responsible for the all_reduce

    # Step 2: orthonormalize
    Q = cholesky_qr(P)                   # m x r

    # Step 3: new right factor (unnormalized for reconstruction; orthonormalized for next-step warm start)
    Vt_unnorm = M.t() @ Q                # n x r
    recon = Q @ Vt_unnorm.t()            # m x n

    # The next-step warm-start V is the orthonormalization of Vt_unnorm
    V_new, _ = torch.linalg.qr(Vt_unnorm)
    return recon, V_new, P_sync


# ---------- Three optimizers -----------------------------------------------------

class MuonOptimizer(torch.optim.Optimizer):
    """
    Plain Muon: heavy-ball momentum + Newton-Schulz orthonormalization +
    uncompressed all-reduce of gradients. The baseline.
    """
    def __init__(self, params, lr=2e-3, momentum=0.95, ns_iter=5):
        defaults = dict(lr=lr, momentum=momentum, ns_iter=ns_iter)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            ns_iter = group["ns_iter"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                assert p.dim() == 2, "Muon expects 2D matrices; route LayerNorms/biases to AdamW"
                g = p.grad

                # Distributed all-reduce of the gradient (UNCOMPRESSED -- this is the
                # cost Muon pays for being communication-bound on small DP groups)
                if dist.is_initialized():
                    dist.all_reduce(g, op=dist.ReduceOp.AVG)

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                M = state["momentum_buffer"]
                M.mul_(mu).add_(g, alpha=1.0 - mu)

                # Newton-Schulz polar factor approximation
                update = newton_schulz(M, n_iter=ns_iter)

                # Scale by the dimension factor (matching Muon's standard scaling)
                scale = max(p.size(0), p.size(1)) ** 0.5 * 0.2
                p.add_(update, alpha=-lr * scale)
        return loss


class EF21MuonOptimizer(torch.optim.Optimizer):
    """
    EF21-Muon: like Muon, but the gradient sent to the all-reduce is the
    error-feedback estimator G^k that converges to the true gradient over
    multiple steps. The all-reduce is still on a FULL-sized matrix; what
    EF21 buys is convergence under quantization or other multiplicative
    compression. With no compressor (identity compressor), this differs
    from plain Muon only in that the "gradient" used by the polar step
    is the EF21 buffer rather than the raw gradient.

    Following Gruntkowska et al. 2025, Algorithm 1: no inner compression
    here, so the buffer just lags by one step.
    """
    def __init__(self, params, lr=2e-3, momentum=0.95, ns_iter=5):
        defaults = dict(lr=lr, momentum=momentum, ns_iter=ns_iter)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            ns_iter = group["ns_iter"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if dist.is_initialized():
                    dist.all_reduce(g, op=dist.ReduceOp.AVG)
                state = self.state[p]
                if "ef21_buffer" not in state:
                    state["ef21_buffer"] = g.clone()
                    state["momentum_buffer"] = torch.zeros_like(p)
                G = state["ef21_buffer"]
                # EF21 update: G^{k+1} = G^k + C(grad - G^k); with C = identity,
                # G^{k+1} = grad, so this collapses to the baseline. We retain
                # the buffer structure for direct comparison with the compressed
                # variant.
                G.copy_(g)

                M = state["momentum_buffer"]
                M.mul_(mu).add_(G, alpha=1.0 - mu)
                update = newton_schulz(M, n_iter=ns_iter)
                scale = max(p.size(0), p.size(1)) ** 0.5 * 0.2
                p.add_(update, alpha=-lr * scale)
        return loss


class EF21PowerSGDOptimizer(torch.optim.Optimizer):
    """
    Muon + EF21 error feedback + PowerSGD-compressed all-reduce on the EF21
    *delta* (not the raw gradient).

    Per-step protocol:
      1. Compute local gradient g_local
      2. delta_local = g_local - G_buffer       (local error-feedback delta)
      3. Compute PowerSGD factors of delta_local
      4. all_reduce the SMALLER P factor (n x r instead of n x m)
      5. Reconstruct compressed delta = recon(P_avg, V)
      6. G_buffer += recon                       (closes the EF21 loop)
      7. Standard Muon step on (mu * M_buffer + (1-mu) * G_buffer)

    The communication savings vs Muon: instead of all_reducing an m x n
    matrix, we all_reduce an m x r matrix. With r << min(m,n) this is a
    several-x reduction in DP-bytes per step.

    Memory cost vs Muon: one extra m x n buffer (the EF21 G buffer).
    """
    def __init__(self, params, lr=2e-3, momentum=0.95, ns_iter=5,
                 powersgd_rank: int = 16):
        defaults = dict(lr=lr, momentum=momentum, ns_iter=ns_iter,
                        powersgd_rank=powersgd_rank)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            ns_iter = group["ns_iter"]
            r = group["powersgd_rank"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                assert p.dim() == 2
                m_dim, n_dim = p.size(0), p.size(1)
                r_eff = min(r, n_dim - 1)
                g_local = p.grad  # NOT yet all-reduced

                state = self.state[p]
                if "ef21_buffer" not in state:
                    state["ef21_buffer"] = torch.zeros_like(p)
                    state["powersgd_V"] = torch.linalg.qr(
                        torch.randn(n_dim, r_eff, device=p.device, dtype=p.dtype)
                    )[0]
                    state["momentum_buffer"] = torch.zeros_like(p)
                G = state["ef21_buffer"]
                V = state["powersgd_V"]
                M_buf = state["momentum_buffer"]

                # First update the momentum buffer with the current (uncompressed)
                # estimator G. The EF21 invariant is that G tracks the true gradient
                # over multiple steps; we use M_buf -- the EWA of G -- to drive
                # the PowerSGD warm-start since it has stable spectrum structure,
                # while the delta below has small/noisy spectrum as G converges.
                #
                # Step order:
                #   1. Compute compressed delta and close the EF21 loop on G
                #   2. Update M_buf from the new G
                #   3. Take the Muon polar-factor step on M_buf
                #   4. Refresh PowerSGD's V from M_buf for next step

                # 1. Compress the EF21 delta and close the loop
                delta_local = g_local - G
                P_local = delta_local @ V                # m x r
                if dist.is_initialized():
                    dist.all_reduce(P_local, op=dist.ReduceOp.AVG)
                Q = cholesky_qr(P_local)                 # m x r
                Vt_unnorm = delta_local.t() @ Q          # n x r
                if dist.is_initialized():
                    dist.all_reduce(Vt_unnorm, op=dist.ReduceOp.AVG)
                recon = Q @ Vt_unnorm.t()                # compressed delta
                G.add_(recon)

                # 2. Update Muon momentum buffer from the new G
                M_buf.mul_(mu).add_(G, alpha=1.0 - mu)

                # 3. Muon polar-factor step
                update = newton_schulz(M_buf, n_iter=ns_iter)
                scale = max(m_dim, n_dim) ** 0.5 * 0.2
                p.add_(update, alpha=-lr * scale)

                # 4. Refresh PowerSGD V from M_buf (which has stable spectrum).
                # One step of subspace iteration on M_buf^T M_buf.
                P_refresh = M_buf @ V                    # m x r
                V_refresh = M_buf.t() @ P_refresh        # n x r
                V_new, _ = torch.linalg.qr(V_refresh)
                state["powersgd_V"] = V_new
        return loss


# ---------- Utility: parameter splitting ----------------------------------------

def split_parameters(model: torch.nn.Module):
    """
    Split a Transformer's parameters into two groups:
      - "matrix" params (2D): for Muon/EF21 variants
      - "other" params (LayerNorm, biases, embeddings): for AdamW
    Following the standard Muon paper setup.
    """
    matrix_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() == 2 and "embed" not in name.lower() and "wte" not in name.lower():
            matrix_params.append(p)
        else:
            other_params.append(p)
    return matrix_params, other_params
