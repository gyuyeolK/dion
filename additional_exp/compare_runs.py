"""
compare_runs.py
===============

Compare multiple training runs and produce the Pareto comparison table for
Appendix H.7. Reads the JSON outputs of train_nanogpt.py.

Usage:
  python compare_runs.py results/muon.json results/ef21_powersgd_r16.json ...

Or with a glob:
  python compare_runs.py results/*.json
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean


def summarize(json_path):
    """Extract a summary record from a train_nanogpt.py output JSON."""
    with open(json_path) as f:
        data = json.load(f)
    args = data["args"]
    records = data["records"]
    final_n = min(50, len(records))
    last = records[-final_n:]
    return {
        "name": Path(json_path).stem,
        "optimizer": args["optimizer"],
        "powersgd_rank": args.get("powersgd_rank", None),
        "steps": len(records),
        "world_size": data.get("world_size", 1),
        "final_loss": mean(r["train_loss"] for r in last),
        "avg_step_ms": mean(r["step_time_ms"] for r in last),
        "peak_mem_mb": max(r["peak_mem_mb"] for r in records),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", help="JSON result files from train_nanogpt.py")
    p.add_argument("--baseline", type=str, default="muon",
                   help="Optimizer name to use as the baseline for delta columns")
    args = p.parse_args()

    summaries = [summarize(p) for p in args.paths]
    summaries.sort(key=lambda s: (s["optimizer"], s.get("powersgd_rank") or 0))

    # Find baseline
    baselines = [s for s in summaries if s["optimizer"] == args.baseline]
    if not baselines:
        print(f"WARNING: no baseline matching --baseline={args.baseline}; using first run")
        baseline = summaries[0]
    else:
        baseline = baselines[0]

    # Print table
    col_widths = {
        "name": 30, "optimizer": 16, "rank": 6, "steps": 7, "world": 6,
        "loss": 10, "step_ms": 10, "mem_mb": 10, "d_loss": 9, "d_time": 9,
    }
    hdr = (f"{'name':<{col_widths['name']}} "
           f"{'optimizer':<{col_widths['optimizer']}} "
           f"{'rank':>{col_widths['rank']}} "
           f"{'steps':>{col_widths['steps']}} "
           f"{'world':>{col_widths['world']}} "
           f"{'final_loss':>{col_widths['loss']}} "
           f"{'step_ms':>{col_widths['step_ms']}} "
           f"{'peak_mb':>{col_widths['mem_mb']}} "
           f"{'d_loss':>{col_widths['d_loss']}} "
           f"{'d_time%':>{col_widths['d_time']}}")
    print(hdr)
    print("-" * len(hdr))

    for s in summaries:
        d_loss = s["final_loss"] - baseline["final_loss"]
        d_time = 100.0 * (s["avg_step_ms"] - baseline["avg_step_ms"]) / baseline["avg_step_ms"]
        rank = str(s["powersgd_rank"]) if s["powersgd_rank"] else "-"
        print(f"{s['name']:<{col_widths['name']}} "
              f"{s['optimizer']:<{col_widths['optimizer']}} "
              f"{rank:>{col_widths['rank']}} "
              f"{s['steps']:>{col_widths['steps']}} "
              f"{s['world_size']:>{col_widths['world']}} "
              f"{s['final_loss']:>{col_widths['loss']}.4f} "
              f"{s['avg_step_ms']:>{col_widths['step_ms']}.2f} "
              f"{s['peak_mem_mb']:>{col_widths['mem_mb']}.0f} "
              f"{d_loss:>+{col_widths['d_loss']}.4f} "
              f"{d_time:>+{col_widths['d_time']}.1f}")

    # Pareto analysis
    print()
    print("Pareto analysis (vs baseline =", baseline["name"], ")")
    print("  A run Pareto-dominates baseline if it is BETTER on all axes:")
    print("    - final_loss <= baseline + 0.02 tolerance")
    print("    - avg_step_ms < baseline")
    print("    - peak_mem_mb <= baseline + 5% tolerance")
    print()
    for s in summaries:
        if s["name"] == baseline["name"]:
            continue
        loss_ok = s["final_loss"] <= baseline["final_loss"] + 0.02
        time_ok = s["avg_step_ms"] < baseline["avg_step_ms"]
        mem_ok = s["peak_mem_mb"] <= baseline["peak_mem_mb"] * 1.05
        if loss_ok and time_ok and mem_ok:
            marker = "✓ Pareto-attractive"
        else:
            failed = []
            if not loss_ok: failed.append(f"loss+{s['final_loss']-baseline['final_loss']:.3f}")
            if not time_ok: failed.append(f"time+{s['avg_step_ms']-baseline['avg_step_ms']:.0f}ms")
            if not mem_ok: failed.append(f"mem+{s['peak_mem_mb']-baseline['peak_mem_mb']:.0f}MB")
            marker = "✗ (" + ", ".join(failed) + ")"
        print(f"  {s['name']:<30} {marker}")


if __name__ == "__main__":
    main()
