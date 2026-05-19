#!/usr/bin/env bash
# Phase 4 full sweep on GPU (4×RTX 3090 environment, single-GPU run).
#
# This is the overnight production run. Splits the sweep into two halves so
# that if d=2048 takes longer than expected, d=768 results are already saved.
#
# Expected runtime per shape (rough, on RTX 3090, fp32):
#   d=768  rectangular:  ~25-30 min  (Phase 3 was ~30 min)
#   d=768  square:       ~20-25 min
#   d=2048 rectangular:  ~3-4 hours
#   d=2048 square:       ~2-3 hours
#   Total per backend:   ~10-12 hours
#   With 2 backends:     ~20-24 hours
#
# Strategy: run d=768 first (faster, validates Phase 3 + adds bare-CQR baseline),
# then d=2048 (the scaling test). Each can be killed independently.

set -e
cd "$(dirname "$0")"

OUT=${1:-./phase4_results}
mkdir -p "$OUT"

echo "=== Phase 4 sweep ==="
echo "Output: $OUT"
echo "Start:  $(date)"

# Stage A: d=768 sweep, both backends. ~6 hours.
echo
echo "--- Stage A: d=768 sweep (both backends) ---"
python3 measure_phase4.py \
  --T 500 --warm_steps 50 --n_replicas 5 \
  --device cuda --shapes d768_only --backends rcqr,cqr_bare \
  --output_dir "$OUT/d768" \
  2>&1 | tee "$OUT/d768_run.log"

echo
echo "Stage A done: $(date)"
python3 analyze_phase4.py --input "$OUT/d768/phase4_trajectory_raw.json"

# Stage B: d=2048 sweep, both backends. ~15-18 hours.
echo
echo "--- Stage B: d=2048 sweep (both backends) ---"
python3 measure_phase4.py \
  --T 500 --warm_steps 50 --n_replicas 5 \
  --device cuda --shapes d2048_only --backends rcqr,cqr_bare \
  --output_dir "$OUT/d2048" \
  2>&1 | tee "$OUT/d2048_run.log"

echo
echo "Stage B done: $(date)"
python3 analyze_phase4.py --input "$OUT/d2048/phase4_trajectory_raw.json"

# Stage C: combined analysis across both widths.
echo
echo "--- Stage C: combined analysis ---"
python3 - << PY
import json
from pathlib import Path
out = Path("$OUT")
a = json.loads((out / "d768" / "phase4_trajectory_raw.json").read_text())
b = json.loads((out / "d2048" / "phase4_trajectory_raw.json").read_text())
combined = {
    "config": {"merged_from": ["d768", "d2048"]},
    "shapes": a["shapes"] + b["shapes"],
    "backends": a["backends"],
    "rows": a["rows"] + b["rows"],
}
(out / "phase4_trajectory_raw.json").write_text(json.dumps(combined, indent=2))
print(f"Combined: {len(combined['rows'])} rows -> {out}/phase4_trajectory_raw.json")
PY

python3 analyze_phase4.py --input "$OUT/phase4_trajectory_raw.json"

echo
echo "=== Phase 4 done: $(date) ==="
echo "Key outputs in $OUT/:"
echo "  phase4_trajectory_raw.json   (full data, ~all rows merged)"
echo "  phase4_summary.json          (by-(backend,shape) aggregates)"
echo "  phase4_kappa_by_width.png    (kappa and rho_DM trajectories)"
echo "  phase4_rho_dion_by_backend.png (rho_DM distribution by backend)"
echo "  phase4_polar_fp64_alignment.png (Conjecture 1 vs 2 discriminator)"
echo "  phase4_failure_rate.csv      (Cholesky failure counts)"
echo "  phase4_paper_snippet.tex     (drop-in LaTeX for paper Appendix G.2.6)"
