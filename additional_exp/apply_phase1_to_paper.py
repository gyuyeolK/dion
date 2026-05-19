#!/usr/bin/env python3
"""
Substitute Phase 1 results into the paper's placeholder fields.

Reads:  phase1_summary.json (output of analyze_phase1.py)
Writes: A new iclr2026_conference.tex with all [PHASE1_*] placeholders replaced.

Usage:
    # After phase1_3seed.sh and analyze_phase1.py have run:
    python apply_phase1_to_paper.py \\
        --summary ~/dion/additional_exp/phase1_results/phase1_summary.json \\
        --tex_in iclr2026_conference.tex \\
        --tex_out iclr2026_conference_phase1.tex

Placeholders replaced:
    [PHASE1_VL_MEAN], [PHASE1_VL_STD], [PHASE1_VL_CI], [PHASE1_VL_P], [PHASE1_VL_CI_VERDICT]
    [PHASE1_ST_MEAN], [PHASE1_ST_STD], [PHASE1_ST_CI], [PHASE1_ST_P]
    [PHASE1_PM_MEAN], [PHASE1_PM_STD], [PHASE1_PM_CI], [PHASE1_PM_P]
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path


def fmt_p(p):
    """Format p-value as LaTeX math."""
    if p is None or (isinstance(p, float) and (p != p)):  # NaN
        return r"$p = $ N/A"
    if p < 0.001:
        return r"$p < 0.001$"
    if p < 0.01:
        return f"$p = {p:.3f}$"
    return f"$p = {p:.2f}$"


def fmt_ci(lo, hi, decimals):
    """Format 95% CI as $[lo, hi]$ with given decimals."""
    fmt = f"{{:+.{decimals}f}}"
    return f"$[{fmt.format(lo)}, {fmt.format(hi)}]$"


def fmt_signed(x, decimals):
    """Signed decimal."""
    fmt = f"${{:+.{decimals}f}}$"
    return fmt.format(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary",
        default=os.path.expanduser("~/dion/additional_exp/phase1_results/phase1_summary.json"),
        help="Path to phase1_summary.json"
    )
    parser.add_argument(
        "--tex_in",
        required=True,
        help="Input .tex file (with [PHASE1_*] placeholders)"
    )
    parser.add_argument(
        "--tex_out",
        required=True,
        help="Output .tex file (with placeholders substituted)"
    )
    args = parser.parse_args()

    # Load Phase 1 summary
    summary_path = Path(args.summary)
    if not summary_path.exists():
        print(f"ERROR: {summary_path} not found.")
        print("Run analyze_phase1.py first.")
        sys.exit(1)

    with open(summary_path) as f:
        s = json.load(f)

    tests = s["tests"]
    vl = tests["val_loss"]
    st = tests["step_time"]
    pm = tests.get("peak_mem", None)

    # Build substitution dict
    subs = {}

    # Validation loss (4 decimals)
    subs["[PHASE1_VL_MEAN]"] = fmt_signed(vl["mean_diff"], 4)
    subs["[PHASE1_VL_STD]"] = f"${vl['std_diff']:.4f}$"
    subs["[PHASE1_VL_CI]"] = fmt_ci(vl["ci95_low"], vl["ci95_high"], 4)
    subs["[PHASE1_VL_P]"] = fmt_p(vl["p_value"])
    subs["[PHASE1_VL_CI_VERDICT]"] = (
        "contains zero" if vl["ci95_low"] < 0 < vl["ci95_high"]
        else "does not contain zero"
    )

    # Step time (1 decimal)
    subs["[PHASE1_ST_MEAN]"] = fmt_signed(st["mean_diff"], 1)
    subs["[PHASE1_ST_STD]"] = f"${st['std_diff']:.1f}$"
    subs["[PHASE1_ST_CI]"] = fmt_ci(st["ci95_low"], st["ci95_high"], 1)
    subs["[PHASE1_ST_P]"] = fmt_p(st["p_value"])

    # Peak memory (1 decimal)
    if pm is not None:
        subs["[PHASE1_PM_MEAN]"] = fmt_signed(pm["mean_diff"], 1)
        subs["[PHASE1_PM_STD]"] = f"${pm['std_diff']:.1f}$"
        subs["[PHASE1_PM_CI]"] = fmt_ci(pm["ci95_low"], pm["ci95_high"], 1)
        subs["[PHASE1_PM_P]"] = fmt_p(pm["p_value"])
    else:
        # If peak_mem missing, use N/A
        for k in ("[PHASE1_PM_MEAN]", "[PHASE1_PM_STD]", "[PHASE1_PM_CI]", "[PHASE1_PM_P]"):
            subs[k] = "N/A"

    # Read input TeX
    tex_in = Path(args.tex_in)
    txt = tex_in.read_text()

    # Apply substitutions
    n_replacements = 0
    for placeholder, value in subs.items():
        # Match either [PHASE1_X] or \texttt{[PHASE1\_X]} (LaTeX-escaped version)
        # \texttt{[PHASE1\_VL\_MEAN]} after expansion becomes literal \texttt{[PHASE1\_VL\_MEAN]}
        # In source, the underscore was escaped as \_
        latex_placeholder = placeholder.replace("_", r"\_")
        latex_wrapped = r"\texttt{" + latex_placeholder + "}"

        n_before = txt.count(latex_wrapped)
        txt = txt.replace(latex_wrapped, value)
        n_replacements += n_before
        print(f"  {placeholder} -> {value}   ({n_before} occurrence{'s' if n_before != 1 else ''})")

    print(f"\nTotal substitutions: {n_replacements}")

    # Check for any remaining placeholders
    remaining = re.findall(r"\\texttt\{\[PHASE1\\?_[A-Z_]+\\?_?[A-Z]*\]\}", txt)
    if remaining:
        print(f"\n[WARNING] {len(remaining)} unsubstituted placeholders still present:")
        for r in set(remaining):
            print(f"  {r}")

    # Write output
    tex_out = Path(args.tex_out)
    tex_out.write_text(txt)
    print(f"\nWrote: {tex_out}")
    print(f"\nNext: compile with `pdflatex {tex_out.name} && bibtex {tex_out.stem} && pdflatex {tex_out.name}` x2")


if __name__ == "__main__":
    main()
