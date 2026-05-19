"""
analyze_and_plot.py
===================

Read /home/claude/measurements/measurements.jsonl and generate:
  1. A summary statistics table (printed to stdout, JSON to disk)
  2. appendix_H_alpha_distribution.png : histogram of measured alpha across shapes
  3. appendix_H_epsilon_trajectory.png : trajectory of epsilon over training steps

Matches the figure references in appendix_H_ef21_powersgd.tex.
"""

import json
from pathlib import Path
from collections import defaultdict
import statistics

import numpy as np
import matplotlib.pyplot as plt


MEAS_DIR = Path("/home/claude/measurements")
OUT_DIR = Path("/home/claude/figures")
OUT_DIR.mkdir(exist_ok=True, parents=True)

WARMUP = 50  # steps before considered steady state


def load_measurements():
    """Load all measurements, returning a dict shape -> list of records."""
    by_shape = defaultdict(list)
    with open(MEAS_DIR / "measurements.jsonl") as f:
        for line in f:
            r = json.loads(line)
            by_shape[r["shape"]].append(r)
    return by_shape


def summary_stats(records, key):
    """Return (median, p5, p95, min, max) for a numeric key."""
    vals = [r[key] for r in records]
    vals_sorted = sorted(vals)
    n = len(vals)
    return {
        "median": statistics.median(vals),
        "p5": vals_sorted[max(0, int(n * 0.05))],
        "p95": vals_sorted[min(n - 1, int(n * 0.95))],
        "min": min(vals),
        "max": max(vals),
        "n": n,
    }


def make_summary_table(by_shape):
    """Print and return a summary table matching the structure expected by
    Table H.4 in the appendix."""
    quantities = ["delta_k", "alpha_measured", "epsilon_k", "rho_DM"]
    print(f"\n{'='*70}")
    print(f"Summary table (steady state, step >= {WARMUP})")
    print(f"{'='*70}")
    table = {}
    for shape, records in by_shape.items():
        steady = [r for r in records if r["step"] >= WARMUP]
        print(f"\n{shape} ({len(steady)} steady samples):")
        table[shape] = {}
        for q in quantities:
            s = summary_stats(steady, q)
            table[shape][q] = s
            print(f"  {q:20s}  median={s['median']:.4e}  "
                  f"p5={s['p5']:.4e}  p95={s['p95']:.4e}  min={s['min']:.4e}")
    return table


def make_alpha_histogram(by_shape):
    """Histogram of alpha_measured, one curve per shape, matching Figure H.1
    in the appendix."""
    fig, ax = plt.subplots(figsize=(9, 5))

    colors = {
        "square_256":    "#d95f02",   # orange (attention-like)
        "mlp_1024x256":  "#1b9e77",   # green (MLP up)
        "mlp_256x1024":  "#7570b3",   # purple (MLP down)
    }
    labels = {
        "square_256":    r"$\mathtt{square\_256}$ (attention-like)",
        "mlp_1024x256":  r"$\mathtt{mlp\_1024\!\times\!256}$ (MLP up)",
        "mlp_256x1024":  r"$\mathtt{mlp\_256\!\times\!1024}$ (MLP down)",
    }

    bins = np.linspace(0.0, 1.0, 51)
    for shape, records in by_shape.items():
        steady = [r["alpha_measured"] for r in records if r["step"] >= WARMUP]
        median = statistics.median(steady)
        ax.hist(steady, bins=bins, alpha=0.55, color=colors[shape],
                label=f"{labels[shape]}: median $\\alpha = {median:.3f}$",
                edgecolor="white", linewidth=0.5)

    ax.set_xlabel(r"Measured compressor contraction $\alpha^k = 1 - \|\mathcal{C}(M^k) - M^k\|_F^2 / \|M^k\|_F^2$")
    ax.set_ylabel("Count")
    ax.set_title(r"Steady-state distribution of $\alpha^k$ across shapes "
                 r"(3 shapes $\times$ 5 seeds $\times$ 150 steady-state steps each)")
    ax.legend(loc="upper left", fontsize=10)
    ax.set_xlim(0, 1.0)
    ax.grid(alpha=0.3, linestyle=':')

    out_path = OUT_DIR / "appendix_H_alpha_distribution.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"\nWrote {out_path}")
    return out_path


def make_epsilon_trajectory(by_shape):
    """Trajectory plot of epsilon_k over training steps, one curve per shape,
    median across replicas with shaded p5-p95 band. Matches Figure H.2."""
    fig, ax = plt.subplots(figsize=(9, 5))

    colors = {
        "square_256":    "#d95f02",
        "mlp_1024x256":  "#1b9e77",
        "mlp_256x1024":  "#7570b3",
    }
    labels = {
        "square_256":    r"$\mathtt{square\_256}$ (attention-like)",
        "mlp_1024x256":  r"$\mathtt{mlp\_1024\!\times\!256}$ (MLP up)",
        "mlp_256x1024":  r"$\mathtt{mlp\_256\!\times\!1024}$ (MLP down)",
    }

    for shape, records in by_shape.items():
        # Group by step
        by_step = defaultdict(list)
        for r in records:
            by_step[r["step"]].append(r["epsilon_k"])
        steps = sorted(by_step.keys())
        medians = [statistics.median(by_step[k]) for k in steps]
        p5 = [sorted(by_step[k])[max(0, int(len(by_step[k]) * 0.05))] for k in steps]
        p95 = [sorted(by_step[k])[min(len(by_step[k]) - 1, int(len(by_step[k]) * 0.95))]
               for k in steps]

        ax.plot(steps, medians, color=colors[shape], linewidth=2.0,
                label=labels[shape])
        ax.fill_between(steps, p5, p95, color=colors[shape], alpha=0.2)

    ax.axvline(WARMUP, color="black", linestyle="--", alpha=0.5,
               label=f"Steady-state cutoff (step {WARMUP})")
    ax.set_xlabel("Optimizer step $k$")
    ax.set_ylabel(r"Subspace tracking error $\varepsilon_k = \|\sin\Theta(\mathcal{V}_\star^k, V^k)\|_{\mathrm{op}}$")
    ax.set_title(r"Trajectory of $\varepsilon_k$ over training (median across 5 replicas; shaded = 5th--95th pctile)")
    ax.legend(loc="center right", fontsize=10)
    ax.set_xlim(0, max(steps))
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3, linestyle=':')

    out_path = OUT_DIR / "appendix_H_epsilon_trajectory.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Wrote {out_path}")
    return out_path


def main():
    by_shape = load_measurements()
    print(f"Loaded {sum(len(r) for r in by_shape.values())} measurements "
          f"across {len(by_shape)} shapes")

    table = make_summary_table(by_shape)
    with open(OUT_DIR / "summary_table.json", "w") as f:
        json.dump(table, f, indent=2)
    print(f"\nWrote {OUT_DIR}/summary_table.json")

    make_alpha_histogram(by_shape)
    make_epsilon_trajectory(by_shape)


if __name__ == "__main__":
    main()
