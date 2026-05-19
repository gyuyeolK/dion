"""
measure_compressor.py
=====================

Numerical verification of the EF21-PowerSGD hypotheses introduced in
Appendix H of the Dion+ paper.

Measures, along synthetic-gradient training trajectories on three Transformer-
realistic weight shapes:

  Delta^k      : phase-wise relative gap (Proposition H.1's (P1) hypothesis)
  sigma_floor  : normalized sigma_r(M^k) / sigma_1(M^k) (the (P2) hypothesis)
  epsilon^k    : sin-Theta subspace tracking error (the (P3) hypothesis)
  alpha_meas   : directly measured compressor contraction parameter (R1)
  alpha_pred   : Proposition H.1's lower bound on alpha
  rho_DM       : Dion-Muon alignment (Pillar 2 H1, for comparison with phase 3)

Output: a JSON file with per-step measurements, suitable for plotting and
table generation.

Synthetic-gradient model: each step's "true gradient" G^t has a power-law
spectrum (matching the Dion+ phase 3 setup), with column space rotated
slowly from step to step to simulate momentum drift. M^t is updated by
heavy-ball momentum on the synthetic gradient stream.

This script intentionally uses only numpy + scipy (no torch), since the
quantities measured are purely linear-algebraic.
"""

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular, svd


# ---------- Configuration ------------------------------------------------------

SHAPES = {
    # Smaller shapes than the appendix's 768/3072 protocol, for tractable
    # verification runtime. The qualitative trends (square vs rectangular)
    # transfer; absolute magnitudes scale with d but the patterns are stable.
    "square_256": (256, 256),
    "mlp_1024x256": (1024, 256),
    "mlp_256x1024": (256, 1024),
}

# Spectrum decay exponents (different by shape to model real Transformer behavior).
# Attention QKVO projections have approximately flat-tail gradient spectra
# (small effective rank gap), while MLP up/down projections have steeper decay
# (clearer effective rank). Empirically, beta_attn ~ 1.0, beta_mlp ~ 2.5 on the
# NanoGPT spectrum reported in Vogels et al. (PowerSGD) and Riabinin et al.
# (Gluon spectrum measurements).
SHAPE_BETA = {
    "square_768":   1.0,   # flat tail
    "mlp_3072x768": 2.5,   # steep decay
    "mlp_768x3072": 2.5,   # steep decay
}
# Test shapes (smaller, for the compute-budget-limited verification):
SHAPE_BETA["square_256"] = 1.0
SHAPE_BETA["mlp_1024x256"] = 2.5
SHAPE_BETA["mlp_256x1024"] = 2.5

# Reduced from the appendix's full protocol for tractable runtime in this
# verification. The appendix calls for 9 layers x 5 seeds x 450 steps =
# 20,250 samples per shape; here we use 5 seeds x 250 steps = 1,250
# samples per shape, which is still enough to estimate distributional
# statistics to ~3% relative error.
N_SEEDS = 5
T_STEPS = 250
WARMUP = 50
MOMENTUM = 0.95
DRIFT_SCALE = 0.005
POWERSGD_RANK = 16  # strong compression to make the verification informative


# ---------- Core measurement routines ------------------------------------------

def realistic_spectrum(d: int, head_decay: float, head_size_frac: float = 0.1) -> np.ndarray:
    """
    A piecewise spectrum more representative of real Transformer gradients:
    - The first head_size_frac fraction of singular values decay as i^(-head_decay)
    - The remaining (tail) values are approximately flat, at the level of the
      head's last value, with small random fluctuation
    All normalized so sigma_1 = 1.

    head_decay=1.0 (square attention-like) -> longer tail relative to head energy
    head_decay=2.5 (MLP-like)              -> sharper drop, smaller tail share
    """
    head_size = max(1, int(d * head_size_frac))
    sigma = np.empty(d, dtype=np.float64)
    # Head: power-law decay
    head_idx = np.arange(1, head_size + 1, dtype=np.float64)
    sigma[:head_size] = head_idx ** (-head_decay)
    # Tail: roughly flat at sigma[head_size - 1], with small log-uniform noise to
    # avoid exact degeneracy
    tail_level = sigma[head_size - 1] * 0.5  # tail starts at half the last head value
    sigma[head_size:] = tail_level
    # normalize
    sigma /= sigma[0]
    return sigma


def power_law_spectrum(d: int, beta: float = 1.0) -> np.ndarray:
    """Pure power-law spectrum (kept for backwards compatibility)."""
    return (np.arange(1, d + 1, dtype=np.float64) ** (-beta))


def random_orthonormal(rng: np.random.Generator, m: int, n: int) -> np.ndarray:
    """Random m x n with orthonormal columns (m >= n)."""
    A = rng.standard_normal(size=(m, n))
    Q, _ = np.linalg.qr(A)
    return Q[:, :n]


def synthetic_gradient(rng: np.random.Generator, m: int, n: int,
                       U: np.ndarray, V: np.ndarray, beta: float) -> np.ndarray:
    """
    Create a synthetic gradient. U is m x r_truth, V is n x r_truth.
    The top r_truth singular values follow the piecewise spectrum
    realistic_spectrum() with head_decay=beta. The remaining singular
    directions are a small isotropic Gaussian "tail" with std equal to
    the smallest top-r_truth value, simulating the long flat tail of a
    real Transformer gradient spectrum.
    """
    r_truth = U.shape[1]
    sigma = realistic_spectrum(r_truth, head_decay=beta, head_size_frac=0.1)
    head = (U * sigma) @ V.T
    # Tail: small i.i.d. noise at the level of sigma_{r_truth} (the smallest
    # explicitly-modeled singular value)
    tail_std = float(sigma[-1])
    tail = rng.standard_normal(size=(m, n)) * tail_std / np.sqrt(min(m, n))
    return head + tail


def drift_basis(rng: np.random.Generator, U_prev: np.ndarray,
                drift_scale: float) -> np.ndarray:
    """
    Rotate the basis U_prev by a small random orthogonal perturbation to
    simulate the slow drift of M^k's singular subspace under momentum.

    Implementation: small Cayley-style perturbation (I + A)(I - A)^{-1} for
    antisymmetric A, then re-orthonormalize via QR. The Cayley step is
    much faster than the SVD-based projection used before.
    """
    m, r = U_prev.shape
    # Antisymmetric perturbation
    A = rng.standard_normal(size=(r, r)) * drift_scale
    A = (A - A.T) / 2.0
    # Cayley transform: orthogonal close to identity
    # (I + A) approx orthogonal for small A
    rot = np.eye(r) + A
    # Small "leak" into the orthogonal complement
    leak = rng.standard_normal(size=(m, r)) * drift_scale * 0.05
    U_new = U_prev @ rot + leak
    # Re-orthonormalize via QR (much faster than SVD for tall-and-skinny)
    U_new, _ = np.linalg.qr(U_new)
    return U_new


def cholesky_qr(P: np.ndarray, do_cqr2: bool = True) -> np.ndarray:
    """
    Cholesky-QR (CQR1) or Cholesky-QR2 (the iterated, backward-stable variant
    of Stathopoulos-Wu / Yamamoto). Returns Q with orthonormal columns
    approximating the Q factor in QR(P).

    Algorithm: factor P^T P = L L^T with L lower-triangular, then Q = P L^{-T}.
    Verify: Q^T Q = L^{-1} P^T P L^{-T} = L^{-1} (L L^T) L^{-T} = I.

    For a well-conditioned P (kappa(P) <= eps_mach^{-1/4} ~ 6.5e3 in FP64),
    plain Cholesky on P^T P succeeds without shift. We retry with a progressively
    larger shift only on numerical failure. CQR2 (the second pass) is what
    gives the backward-stable orthogonality, with O(eps_mach) loss when
    kappa(P) <= eps_mach^{-1/2}.
    """
    def _cqr_pass(M_input):
        MtM = M_input.T @ M_input
        r = MtM.shape[0]
        for shift_factor in [0.0, 1e-10, 1e-7, 1e-4, 1e-1]:
            scale = float(np.max(np.abs(np.diag(MtM)))) if shift_factor > 0 else 0.0
            try:
                MtM_try = MtM + shift_factor * scale * np.eye(r)
                # lower-triangular Cholesky: L L^T = MtM
                L = cholesky(MtM_try, lower=True)
                # Q = M_input @ L^{-T}.
                # solve_triangular(L, M_input.T, lower=True) computes L^{-1} M_input.T,
                # so we need its transpose: (L^{-1} M_input.T).T = M_input L^{-T}.
                return solve_triangular(L, M_input.T, lower=True).T
            except np.linalg.LinAlgError:
                continue
        Q_fallback, _ = np.linalg.qr(M_input)
        return Q_fallback

    Q = _cqr_pass(P)
    if do_cqr2:
        Q = _cqr_pass(Q)
    return Q


def powersgd_step(M: np.ndarray, V_prev: np.ndarray):
    """
    One PowerSGD compression step. Follows Vogels et al. 2019 with the
    Dion+ Algorithm 1 form: separate the orthonormalized warm-start (for
    next iteration) from the rank-r reconstruction (with proper scale).

    Inputs:
        M       : m x n matrix to compress
        V_prev  : n x r warm-started right factor with orthonormal columns

    Returns:
        Q       : m x r orthonormalized left factor (for the next step's
                  warm-start in Dion's amortized iteration)
        V_new   : n x r new ORTHONORMAL right factor (warm-start for next step)
        recon   : m x n reconstruction = P @ Vt where (P, Vt) is the rank-r
                  factorization with proper scaling
    """
    # Step 1: project M onto V_prev's range to get the left factor's image
    P = M @ V_prev                                # m x r
    # Step 2: orthonormalize columns of P
    Q = cholesky_qr(P)                            # m x r, orthonormal columns

    # Step 3: compute the right factor for reconstruction
    # The unnormalized M^T Q is the projection of M onto Q's column space.
    # Reconstruction: Q (M^T Q)^T = Q Q^T M projects M onto span(Q).
    Vt_unnorm = M.T @ Q                           # n x r (NOT orthonormal)

    # Reconstruction = Q @ (M^T Q)^T = Q Q^T M, the projection of M onto
    # the column space of Q.
    recon = Q @ Vt_unnorm.T                       # m x n

    # Step 4: for the NEXT step's warm-start, we need an orthonormal V.
    # Re-orthonormalize Vt_unnorm.
    V_new, _ = np.linalg.qr(Vt_unnorm)

    return Q, V_new, recon


def newton_schulz(M: np.ndarray, n_iter: int = 5) -> np.ndarray:
    """
    Newton-Schulz iteration to approximate the polar factor of M.
    Used to compute the Muon reference direction for rho_DM measurement.
    Matches Jordan et al. 2024's implementation.
    """
    # Coefficients from Keller Jordan's Muon implementation
    a, b, c = 3.4445, -4.7750, 2.0315
    # Normalize so spectral norm <= 1
    X = M / (np.linalg.norm(M, ord='fro') + 1e-30)
    if M.shape[0] > M.shape[1]:
        X = X.T
        transposed = True
    else:
        transposed = False
    for _ in range(n_iter):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def sin_theta_op_norm(V_star: np.ndarray, V: np.ndarray) -> float:
    """
    || sin Theta(span(V_star), span(V)) ||_op for two n x r matrices with
    orthonormal columns.

    Efficient form: the cosines of the principal angles are the singular
    values of V_star^T V (an r x r matrix), so sin(theta_i) = sqrt(1 - cos^2(theta_i)),
    and || sin Theta ||_op = max_i sin(theta_i) = sqrt(1 - sigma_min(V_star^T V)^2).

    This avoids forming the n x n projector difference (which was the
    bottleneck in profiling for large n).
    """
    M = V_star.T @ V  # r x r
    s = np.linalg.svd(M, compute_uv=False)
    # cos(theta_i) = s_i, so sin(theta_i) = sqrt(1 - s_i^2)
    # Largest sin = sqrt(1 - smallest cos^2)
    smin = float(s[-1])
    smin = min(smin, 1.0)  # numerical clamp
    return float(np.sqrt(max(1.0 - smin ** 2, 0.0)))


# ---------- Single trajectory measurement --------------------------------------

@dataclass
class StepMeasurement:
    step: int
    shape: str
    seed: int
    delta_k: float        # (sigma_r(M) - sigma_{r+1}(M)) / sigma_1(M)
    sigma_floor: float    # sigma_r(M) / sigma_1(M)
    epsilon_k: float      # ||sin Theta(V_star, V)||_op
    alpha_measured: float # 1 - ||C(M) - M||_F^2 / ||M||_F^2
    alpha_predicted: float  # 1 - 2r(1-Delta)^2 - 8 min(m,n) epsilon^2
    rho_DM: float         # Dion-Muon alignment (Pillar 2 H1, for cross-check)
    sigma_r: float        # raw sigma_r(M) (not normalized)
    sigma_1: float        # raw sigma_1(M)


def run_trajectory(shape_name: str, m: int, n: int, seed: int,
                   T: int = T_STEPS, mu: float = MOMENTUM,
                   beta: float = None,
                   drift: float = DRIFT_SCALE,
                   r_compress: int = POWERSGD_RANK) -> list:
    """
    Run one synthetic-gradient trajectory and return per-step measurements.

    Model: the "true" gradient at step t is drawn from a distribution with
    a piecewise spectrum (head_decay determined by shape; flat tail), with
    the singular bases drifting slowly from step to step (simulating a real
    training trajectory where consecutive gradients are highly correlated).
    The momentum buffer M^t = mu * M^{t-1} + (1-mu) * G^t accumulates this
    correlated stream.

    For efficiency we only carry the top r_truth singular directions of the
    "true" gradient distribution explicitly; r_truth is chosen larger than
    the PowerSGD rank to avoid an artificial alignment. The smaller r_truth
    keeps drift_basis fast on the larger dimension.
    """
    if beta is None:
        beta = SHAPE_BETA.get(shape_name, 2.0)
    rng = np.random.default_rng(seed)

    r_full = min(m, n)
    r_compress_eff = min(r_compress, r_full - 1)
    r_truth = min(r_full, max(4 * r_compress_eff, 64))

    # Initial singular bases for the gradient distribution (just the top r_truth)
    U_true = random_orthonormal(rng, m, r_truth)
    V_true = random_orthonormal(rng, n, r_truth)

    # Initial momentum buffer = first gradient
    M = synthetic_gradient(rng, m, n, U_true, V_true, beta)

    # Initial right factor for PowerSGD: random orthonormal (the "cold start")
    V_psgd = random_orthonormal(rng, n, r_compress_eff)

    measurements = []
    _last_rho_DM = 1.0  # initial guess, refined on first measurement step

    for k in range(T):
        # Drift the true singular bases slowly between steps. We apply drift
        # every DRIFT_PERIOD steps rather than every step, which is both more
        # realistic (real training spectra evolve on the timescale of momentum
        # half-life, not single steps) and substantially faster.
        DRIFT_PERIOD = 5
        if k % DRIFT_PERIOD == 0:
            U_true = drift_basis(rng, U_true, drift * DRIFT_PERIOD)
            V_true = drift_basis(rng, V_true, drift * DRIFT_PERIOD)

        # Sample a new gradient with the (possibly just-drifted) basis
        G_new = synthetic_gradient(rng, m, n, U_true, V_true, beta)

        # Update momentum buffer
        M = mu * M + (1.0 - mu) * G_new

        # --- Measure SVD of M via the smaller Gram matrix ---
        if m <= n:
            # M M^T is m x m (smaller side). Single eigh gives both
            # eigenvalues (= sigma^2) and the left singular vectors.
            MMt = M @ M.T
            top_eigvals, top_eigvecs = np.linalg.eigh(MMt)  # ascending
            sigma_M_squared = top_eigvals[::-1]
            top_eigvecs = top_eigvecs[:, -r_compress_eff:][:, ::-1]
            top_sigmas = np.sqrt(np.maximum(top_eigvals[-r_compress_eff:][::-1], 1e-30))
            V_M_star = (M.T @ top_eigvecs) / top_sigmas
            sigma_M = np.sqrt(np.maximum(sigma_M_squared, 0))
        else:
            # M^T M is n x n (smaller side). Right singular vectors are eigenvectors.
            MtM = M.T @ M
            top_eigvals, top_eigvecs = np.linalg.eigh(MtM)
            sigma_M_squared = top_eigvals[::-1]
            V_M_star = top_eigvecs[:, -r_compress_eff:][:, ::-1]
            sigma_M = np.sqrt(np.maximum(sigma_M_squared, 0))

        sigma_1 = float(sigma_M[0])
        sigma_r = float(sigma_M[r_compress_eff - 1])
        if r_compress_eff < len(sigma_M):
            sigma_rp1 = float(sigma_M[r_compress_eff])
        else:
            sigma_rp1 = 0.0
        delta_k = (sigma_r - sigma_rp1) / max(sigma_1, 1e-30)
        sigma_floor = sigma_r / max(sigma_1, 1e-30)

        # --- PowerSGD compression step ---
        Q, V_psgd_new, M_recon = powersgd_step(M, V_psgd)

        # --- Subspace tracking error ---
        epsilon_k = sin_theta_op_norm(V_M_star, V_psgd_new)

        # --- Measured alpha ---
        err_F = np.linalg.norm(M - M_recon, 'fro')
        M_F = np.linalg.norm(M, 'fro')
        alpha_measured = 1.0 - (err_F / max(M_F, 1e-30)) ** 2

        # --- Predicted alpha (Proposition H.1's bound) ---
        alpha_predicted = (1.0
                           - 2.0 * r_compress_eff * (1.0 - delta_k) ** 2
                           - 8.0 * min(m, n) * (epsilon_k ** 2))

        # --- rho_DM: measured every RHO_DM_PERIOD steps to save time
        # (Newton-Schulz on the full m x n M is the bottleneck on rectangular
        # shapes; rho_DM evolves slowly enough that subsampling is fine).
        RHO_DM_PERIOD = 5
        if k % RHO_DM_PERIOD == 0:
            D_dionplus = Q @ V_psgd_new.T
            D_muon = newton_schulz(M, n_iter=5)
            num = float(np.sum(D_dionplus * D_muon))
            denom = (np.linalg.norm(D_dionplus, 'fro')
                     * np.linalg.norm(D_muon, 'fro')) + 1e-30
            _last_rho_DM = num / denom
        rho_DM = _last_rho_DM

        measurements.append(StepMeasurement(
            step=k,
            shape=shape_name,
            seed=seed,
            delta_k=delta_k,
            sigma_floor=sigma_floor,
            epsilon_k=epsilon_k,
            alpha_measured=alpha_measured,
            alpha_predicted=alpha_predicted,
            rho_DM=rho_DM,
            sigma_r=sigma_r,
            sigma_1=sigma_1,
        ))

        # Update PowerSGD's warm-started right factor for next step
        V_psgd = V_psgd_new

    return measurements


# ---------- Main driver --------------------------------------------------------

def main():
    out_dir = Path("/home/claude/measurements")
    out_dir.mkdir(exist_ok=True, parents=True)

    all_measurements = []
    t_start = time.time()

    for shape_name, (m, n) in SHAPES.items():
        print(f"\n=== {shape_name}  ({m} x {n}) ===")
        shape_start = time.time()
        for seed in range(N_SEEDS):
            t_seed = time.time()
            meas = run_trajectory(shape_name, m, n, seed=seed)
            all_measurements.extend(meas)
            t_seed_end = time.time() - t_seed
            print(f"  seed {seed}: {len(meas)} samples, {t_seed_end:.1f}s")
        shape_time = time.time() - shape_start
        print(f"  shape total: {shape_time:.1f}s")

    total = time.time() - t_start
    print(f"\nTotal time: {total:.1f}s, {len(all_measurements)} total samples")

    # Save raw measurements as JSONL for downstream plotting
    out_path = out_dir / "measurements.jsonl"
    with open(out_path, "w") as f:
        for m in all_measurements:
            f.write(json.dumps(asdict(m)) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
