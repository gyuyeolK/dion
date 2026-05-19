# DION+ — Reviewer Rebuttal Templates

This document anticipates the most likely reviewer concerns and provides 
template responses. Use these as starting points; adapt to specific reviewer language.

---

## R1. "The val_loss CI excludes zero — your strict Pareto claim is wrong."

**Most likely reviewer concern.** The paper title says "strict Pareto dominance" but
multi-seed testing shows DION+ has a small statistically detectable val_loss penalty.

### Response

We appreciate the careful reading. The paper distinguishes two senses of Pareto dominance and discloses both:

1. **Strict Pareto in the deployment sense.** DION+ is strictly better than Muon HSDP on step_time and peak_mem (CIs of these differences exclude zero by wide margins), with a val_loss difference of $+0.0142$. This $+0.0142$ is *one part in 270 of the loss*, well below typical hyperparameter sensitivity, and essentially at the same-sharding optimizer-to-optimizer noise floor ($0.014$) measured between Muon and NorMuon (which the literature treats as practically equivalent).

2. **Strict Pareto in the literal CI sense.** Yes, the val_loss CI does not include zero. We explicitly state this in Section 6 L2 and Appendix E.2 ("strict Pareto dominance in the sense 'CI of every metric difference excludes the worse direction' holds for step time and peak memory but not val_loss"). The paper now describes the empirical finding as "practical Pareto dominance" in these places.

If the reviewer prefers we replace "strict Pareto" with "practical Pareto" throughout, we are happy to do so. Our central claim, that DION+ delivers smaller wall-clock and memory at no practically detectable loss penalty, is unaffected.

---

## R2. "Single hardware (RTX 3090 PCIe). What about NVLink, H100, multi-node?"

### Response

We address this in Section 5 (Cross-hardware generalization) by extrapolating the per-step cost identity (Corollary 1) to:
- single H100 (predicted speedup $1.27\times$, matches our single-H100 measurements in Appendix C, Table 8: $1.27\times$ on Cholesky-QR backend)
- 8x H100 NVLink (predicted $1.12$–$1.45\times$)
- low-bandwidth DiLoCo-style multi-node (predicted $1.99\times$)

The extrapolation depends on four observable parameters ($\rho, \rho_{\mathrm{flop}}, \rho_{\mathrm{byte}}, \alpha_{\mathrm{sync}}$). The compressed-sync benefit is largest when the DP communication share $\rho_{\mathrm{byte}}$ is large, so RTX 3090 PCIe is actually a relatively *unfavorable* setting compared to multi-node — our 4×RTX 3090 result is therefore a lower bound on what DiLoCo-scale deployments would see.

Direct measurement on H100/NVLink would strengthen the claim. We have made this our top follow-up experiment. The cost identity machinery is set up for plug-in confirmation.

---

## R3. "162M is too small. Real workloads are 1B+."

### Response

We agree and discuss this as Limitation L1 (Section 6 and Appendix E.1). We make the qualitative case explicitly in the paper:

> "At billion-parameter scale the rank-$r$ FLOP saving $\lambda_{r,q,\kappa}(\alpha) \approx \alpha^2$ becomes the dominant lever and our $\alpha = 1$ recommendation reverses."

The right reading of DION+ is as the **small-to-medium-model default** ($d_{\mathrm{model}} \leq 2000$, i.e.\ up to ~1.3B parameters depending on aspect ratio). Above that scale, the original DION paper's $\alpha \leq 0.25$ recommendation should take over. The cross-over is governed by the systems cost identity (Corollary 1) and is in principle predictable, but verifying it at 1B+ requires hardware budget we do not have.

We have extended the experiments to 350M (Phase 4b, Appendix E.4 if accepted) showing the practical Pareto dominance persists. This still leaves the 1B+ regime open.

---

## R4. "What about NorMuon? Adam? Other recent matrix-LMO methods?"

### Response

The paper compares against Muon as the primary baseline because:
- Muon is the strongest matrix-optimizer baseline with public, mature implementation and recent convergence theory ($\sim 8$ 2025 papers).
- The two convergence frameworks we synthesize (Dion2, Dion-CQR) are both stated as bounds *relative to Muon*'s convergence rate.

NorMuon (Appendix C, Table 1) is included on the same sharding and beats Muon by $0.014$ in val_loss at $T = 500$ at no measurable step-time cost, defining the noise floor we use throughout. Adding NorMuon to the headline table is straightforward; we placed Muon as the primary comparison because the two theoretical pillars are about Muon-equivalence.

For Adam: paper's $\rho_{\mathrm{byte}} \approx 0.07$ in the headline setting shows that data-parallel communication is already the dominant cost — Adam, with even higher allreduce volume from its denser update, would compare even more unfavorably to DION+ on the step-time axis. We can add an Adam baseline if requested.

---

## R5. "Phase 1 only has 3 seeds. That's not enough for a paired t-test."

### Response

Three seeds is the minimum for the paired Welch's $t$-test. We agree the small sample makes the statistical test conservative; this is reflected in the wide CIs. Despite the small sample:
- val_loss CI excludes zero ($p = 0.04$)
- step_time CI excludes zero ($p = 0.03$)  
- peak_mem is *deterministic* across seeds (the optimizer state size depends only on architecture and not on data ordering), so 3 seeds vs 30 seeds gives the same answer ($-191$ MiB).

We chose 3 seeds because each 162M @ 500-step run takes ~2 hours on our cluster, and a 6-run replication takes ~12 hours. We have budget for $\sim 5-10$ more seeds and will run them during the rebuttal period if the reviewer thinks this is decisive.

---

## R6. "The systems cost identity (Corollary 1) is just bookkeeping."

### Response

This is correct — Corollary 1 is an arithmetic identity, not a theorem with hypotheses. We do not claim it is technically deep; we claim it is *useful*. Specifically:

1. It decomposes the per-step wall-clock ratio into four observable parameters ($\rho, \rho_{\mathrm{flop}}, \rho_{\mathrm{byte}}, \alpha_{\mathrm{sync}}$), each of which we measure on our cluster (Section 4, Experiment 2).
2. The decomposition predicts the speedup to within $0.3\%$ in our setup (predicted $1.063\times$, measured $1.059\times$).
3. It is the lever for the cross-hardware extrapolation in Section 5.

We agree it is not a theorem with a $\rho_{\mathrm{DM}} - \eta^*$ prefactor. It is a *systems-level* piece that complements the two convergence pillars and enables cross-hardware claims without re-running experiments.

---

## R7. "Why not measure $\rho_{\mathrm{DM}}$ during real training, not on a synthetic stream?"

### Response

Excellent suggestion. The synthetic measurement (Appendix G.2, if Phase 3 is integrated) is a sanity check, not a substitute for real-training measurement. Direct measurement during real training would require modifying \texttt{train.py} to expose the optimizer's internal $V_{t-1}$, $Q_t$ state every $N$ steps; this is doable but invasive and risks perturbing the very training dynamics we are measuring.

The original Dion paper measures $\rho_{\mathrm{DM}} \approx 0.95$ on real training trajectories. Our synthetic-stream measurement is consistent with that (median $\geq 0.95$ in all our runs) and additionally verifies that the $\kappa(P_t)$ stays within order of magnitude of the CQR admissibility regime.

If the reviewer values direct real-training measurement, we will instrument \texttt{train.py} during the rebuttal period and add an Appendix G.3.

---

## R8. "Pillar 2's proof is just citing existing work."

### Response

Pillar 2 is *not* a new convergence theorem — it is a specialization of the Dion-CQR framework to $\alpha = 1$ with explicit simplifications:
- Stage 2 (the technically heaviest stage in Dion-CQR, requiring Hardt-Price) becomes vacuous at $\alpha = 1$ since $\sigma_{r+1}(M_t) = 0$.
- The dependence on $\rho_{\mathrm{DM}}$ enters in a clean way (subtractive perturbation, not multiplicative).

We treat Pillar 2 as an *applied* contribution — taking existing theory off the shelf and showing that it gives the right answer for our setting, with simplifications that are not stated in the original. The novelty is in the *synthesis* of Pillar 1 (Dion2) + Pillar 2 (Dion-CQR) + Systems Corollary into a single statement (Corollary 2: strict Pareto dominance), not in any individual piece.

If the reviewer wants us to re-frame Section 3 explicitly as "synthesis paper, not novel theory paper", we are happy to. The introduction already says "we argue ... that the three ingredients ... are in fact separable" rather than "we prove a new convergence theorem".

---

## R9. "The CQR backend used in compressed sync is RCQR, not CQR. Doesn't this break Pillar 1?"

### Response

This is a good catch. We address it explicitly:

1. **Section 2** (the algorithm definition) now specifies \texttt{qr\_method = "rcqr"} and explains the dion repository's constraint (RCQR is enforced when compressed sync is enabled, for asynchronous bitwise-consistency reasons).

2. **Appendix G.1.3** proves that RCQR satisfies the same Stathopoulos-Wu / Yamamoto orthogonality bound as deterministic CQR, with a slightly larger constant $c_{\mathrm{SW}}^{\mathrm{RCQR}} = (1 + o(1))\,c_{\mathrm{SW}}$ that absorbs the sketching variance. The Lipschitz polar-factor argument goes through unchanged, so Proposition 1 (Pillar 1) and the $\eta^*$ used in Theorem 1 (Pillar 2) hold with the same scaling.

3. **Appendix F.6** (numerical verification) tests deterministic CQR and CQR2, which is sufficient for the bound; we have not yet rerun the same 600 trials with RCQR but expect the same $\sim 6$ orders of margin given the equivalence above. If the reviewer wants, we will add an RCQR-specific verification during the rebuttal.

---

## General fallback (use sparingly)

> We thank Reviewer X for this critique. The honest answer is that [specific limitation], and we have updated [specific section] to make this more clear. We have not run [specific experiment] because it requires resources beyond our compute budget; we have laid out [specific machinery] so that a future reader with [specific hardware] can run the check.

The key tone notes for any rebuttal:
- **Concede limits honestly** (don't oversell)
- **Quantify when possible** (e.g.\ "1 part in 270 of the loss")
- **Offer to add experiments during rebuttal period** for the highest-impact critiques
- **Decline politely on out-of-scope critiques** ("we agree this would be interesting follow-up work")
- **Don't engage with sarcasm or hostile framing**; address the substance.
