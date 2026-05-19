#!/usr/bin/env python3
"""
Phase 4 log analyzer.

Reads ~/dion/additional_exp/phase4{a,b}_results/*.log produced by the runner
scripts, extracts the headline metrics (val_loss, step_avg, peak_mem) and
writes phase4_summary_{T2000,350M}.json with paired (DION+ - Muon) differences.

Usage:
    python analyze_phase4.py --variant long_horizon   # Phase 4a (T=2000)
    python analyze_phase4.py --variant 350M           # Phase 4b
    python analyze_phase4.py --variant auto           # auto-detect from existing dirs
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HOME = Path(os.path.expanduser("~"))
EXP_DIR = HOME / "dion" / "additional_exp"


def parse_log(path: Path) -> dict:
    """Extract metrics from a single training log."""
    txt = path.read_text(errors="replace")

    # Final val_loss (last occurrence; matches both 'val_loss:X.XX' and 'val_loss=X.XX')
    val_matches = re.findall(r"val_loss[=:]([0-9]+\.[0-9]+)", txt)
    final_val = float(val_matches[-1]) if val_matches else None

    # Step times (one per step; ms)
    step_matches = re.findall(r"step_avg:([0-9]+\.?[0-9]*)ms", txt)
    if step_matches:
        step_arr = [float(s) for s in step_matches]
        # Skip first 5% (warm-up / compilation), use median of rest
        skip = max(1, len(step_arr) // 20)
        median_step = float(np.median(step_arr[skip:]))
        mean_step = float(np.mean(step_arr[skip:]))
    else:
        median_step = mean_step = None

    # Peak memory (MiB)
    mem_match = re.search(r"Peak memory consumption:\s*(\d+)\s*MiB", txt)
    peak_mem = int(mem_match.group(1)) if mem_match else None

    # Val curve (step, val_loss) pairs
    val_curve = []
    for m in re.finditer(r"step:(\d+)/\d+\s+.*?val_loss[=:]([0-9]+\.[0-9]+)", txt):
        val_curve.append([int(m.group(1)), float(m.group(2))])

    return {
        "log_path": str(path),
        "final_val_loss": final_val,
        "median_step_ms": median_step,
        "mean_step_ms": mean_step,
        "peak_mem_mib": peak_mem,
        "val_curve": val_curve,
        "n_step_records": len(step_matches),
    }


def pair_runs(results_dir: Path, suffix: str) -> dict:
    """Find muon vs dionplus paired runs in results_dir."""
    logs = sorted(results_dir.glob("*.log"))
    if not logs:
        return {"error": f"no .log files in {results_dir}"}

    runs = {}
    for log in logs:
        # Filenames look like: muon_hsdp_T2000_seed42.log or dionplus_hsdp_350M_seed42.log
        name = log.stem
        parsed = parse_log(log)
        runs[name] = parsed

    # Find paired (muon, dionplus) by seed
    seeds = set()
    for name in runs:
        m = re.search(r"seed(\d+)", name)
        if m:
            seeds.add(int(m.group(1)))

    pairs = []
    for seed in sorted(seeds):
        muon = next((r for n, r in runs.items() if n.startswith("muon_") and f"seed{seed}" in n), None)
        dion = next((r for n, r in runs.items() if n.startswith("dionplus_") and f"seed{seed}" in n), None)
        if muon and dion and muon["final_val_loss"] is not None and dion["final_val_loss"] is not None:
            pair = {
                "seed": seed,
                "muon": {
                    "val_loss": muon["final_val_loss"],
                    "step_ms": muon["median_step_ms"],
                    "peak_mem_mib": muon["peak_mem_mib"],
                },
                "dionplus": {
                    "val_loss": dion["final_val_loss"],
                    "step_ms": dion["median_step_ms"],
                    "peak_mem_mib": dion["peak_mem_mib"],
                },
                "delta_val_loss_dionplus_minus_muon": dion["final_val_loss"] - muon["final_val_loss"],
                "delta_step_ms_muon_minus_dionplus":
                    (muon["median_step_ms"] - dion["median_step_ms"])
                    if (muon["median_step_ms"] is not None and dion["median_step_ms"] is not None)
                    else None,
                "step_speedup_pct":
                    (100 * (muon["median_step_ms"] - dion["median_step_ms"]) / muon["median_step_ms"])
                    if (muon["median_step_ms"] not in (None, 0) and dion["median_step_ms"] is not None)
                    else None,
                "delta_peak_mem_mib_muon_minus_dionplus":
                    (muon["peak_mem_mib"] - dion["peak_mem_mib"])
                    if (muon["peak_mem_mib"] is not None and dion["peak_mem_mib"] is not None)
                    else None,
            }
            pairs.append(pair)

    return {
        "results_dir": str(results_dir),
        "suffix": suffix,
        "all_runs": runs,
        "pairs": pairs,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["long_horizon", "350M", "auto"], default="auto")
    p.add_argument("--results_dir", default=None,
                   help="override results directory (default: ~/dion/additional_exp/phase4{a,b}_results)")
    args = p.parse_args()

    if args.variant == "long_horizon":
        results_dir = Path(args.results_dir) if args.results_dir else (EXP_DIR / "phase4a_results")
        suffix = "T2000"
    elif args.variant == "350M":
        results_dir = Path(args.results_dir) if args.results_dir else (EXP_DIR / "phase4b_results")
        suffix = "350M"
    else:  # auto
        if args.results_dir:
            results_dir = Path(args.results_dir)
            suffix = "auto"
        else:
            cands = [(EXP_DIR / "phase4a_results", "T2000"),
                     (EXP_DIR / "phase4b_results", "350M")]
            found = [(d, s) for d, s in cands if d.exists() and list(d.glob("*.log"))]
            if not found:
                print(f"No phase4 results found under {EXP_DIR}/phase4{{a,b}}_results.")
                sys.exit(1)
            results_dir, suffix = found[0]
            print(f"Auto-detected: {results_dir} (suffix={suffix})")

    if not results_dir.exists():
        print(f"ERROR: {results_dir} does not exist.")
        sys.exit(1)

    summary = pair_runs(results_dir, suffix)

    out_path = results_dir / f"phase4_summary_{suffix}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")

    # Pretty-print headline
    print()
    print("=" * 60)
    print(f"Phase 4 ({suffix}) headline")
    print("=" * 60)
    for pair in summary.get("pairs", []):
        print(f"\nseed={pair['seed']}")
        m, d = pair["muon"], pair["dionplus"]
        print(f"  Muon HSDP:   val_loss={m['val_loss']}, step={m['step_ms']:.1f}ms, peak_mem={m['peak_mem_mib']} MiB"
              if m["step_ms"] is not None else f"  Muon HSDP:   val_loss={m['val_loss']} (incomplete)")
        print(f"  DION+ HSDP:  val_loss={d['val_loss']}, step={d['step_ms']:.1f}ms, peak_mem={d['peak_mem_mib']} MiB"
              if d["step_ms"] is not None else f"  DION+ HSDP:  val_loss={d['val_loss']} (incomplete)")
        print(f"  Delta val_loss (DION+ - Muon): {pair['delta_val_loss_dionplus_minus_muon']:+.4f}")
        if pair["delta_step_ms_muon_minus_dionplus"] is not None:
            print(f"  Delta step_time (Muon - DION+): {pair['delta_step_ms_muon_minus_dionplus']:+.1f} ms "
                  f"({pair['step_speedup_pct']:+.1f}%)")
        if pair["delta_peak_mem_mib_muon_minus_dionplus"] is not None:
            print(f"  Delta peak_mem (Muon - DION+):  {pair['delta_peak_mem_mib_muon_minus_dionplus']:+d} MiB")

    incomplete = [n for n, r in summary.get("all_runs", {}).items()
                  if r["final_val_loss"] is None or r["peak_mem_mib"] is None]
    if incomplete:
        print(f"\nIncomplete runs (no Peak memory or val_loss found): {incomplete}")


if __name__ == "__main__":
    main()
