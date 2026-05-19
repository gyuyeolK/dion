#!/usr/bin/env python3
"""
Apply a small patch to train.py that dumps momentum buffer M_t at a specified
step. The dump is read by verify_pillar1.py to compute both DION+ and Muon
update directions from identical state.

What the patch does:
  - Adds env var DUMP_MOMENTUM_AT_STEP=<step number>
  - At that step, before the optimizer step, saves all 2D weight matrices'
    momentum buffer M_t to /tmp/momentum_dump_step{N}.pt
  - Continues training normally (so Phase 1 run is not disturbed)

Usage:
    python ~/dion/additional_exp/save_checkpoint_patch.py

After patch is applied, set the env var when running:
    DUMP_MOMENTUM_AT_STEP=250 SEED=42 torchrun ... train.py ...

Idempotent: running this multiple times only patches once.
"""

import os
import re
import sys
from pathlib import Path

HOME = Path(os.path.expanduser('~'))
TRAIN_PY = HOME / 'dion' / 'dion' / 'train.py'
BACKUP = HOME / 'dion' / 'dion' / 'train.py.phase2_bak'

PATCH_MARKER = '# ===== Momentum dump (added by Phase 2 patch) ====='
PATCH_CODE = '''
        # ===== Momentum dump (added by Phase 2 patch) =====
        import os as _os, torch as _torch
        _dump_step = _os.environ.get('DUMP_MOMENTUM_AT_STEP', None)
        if _dump_step is not None and step == int(_dump_step):
            _dump = {}
            for _name, _p in model.named_parameters():
                if _p.ndim >= 2:  # only 2D+ params get matrix-valued optimizers
                    # Find optimizer state for this parameter
                    for _opt in optimizers:
                        if _p in _opt.state:
                            _s = _opt.state[_p]
                            for _k in ['momentum_buffer', 'exp_avg', 'M', 'm', 'momentum']:
                                if _k in _s:
                                    _dump[_name + ':momentum'] = _s[_k].detach().cpu().clone()
                                    break
                            # Also dump the parameter itself
                            _dump[_name + ':param'] = _p.detach().cpu().clone()
                            # Dump Dion's right factor V if present
                            for _k in ['V', 'V_t', 'right_factor']:
                                if _k in _s:
                                    _dump[_name + ':V'] = _s[_k].detach().cpu().clone()
                                    break
                            break
            # Also dump grad if accessible
            for _name, _p in model.named_parameters():
                if _p.ndim >= 2 and _p.grad is not None:
                    _dump[_name + ':grad'] = _p.grad.detach().cpu().clone()
            if _torch.distributed.get_rank() == 0:
                _path = f'/tmp/momentum_dump_step{step}.pt'
                _torch.save(_dump, _path)
                print(f'[Phase 2] Dumped {len(_dump)} tensors to {_path}', flush=True)
        # ==================================================
'''

def apply_patch():
    if not TRAIN_PY.exists():
        print(f"ERROR: train.py not found at {TRAIN_PY}")
        sys.exit(1)

    txt = TRAIN_PY.read_text()

    if PATCH_MARKER in txt:
        print(f"Patch already applied to {TRAIN_PY}. Nothing to do.")
        return

    # Find the training loop: look for the optimizer step
    # In dion's train.py, optimizer step is typically inside a "for step in range(...)" loop
    # We insert the dump BEFORE the optimizer.step() call (so momentum hasn't been updated yet,
    # but the gradient is computed and momentum from previous step is available)
    
    # Locate the line where optimizer step is called (typical pattern: 'optimizer.step()')
    # Try multiple patterns
    patterns = [
        # Pattern 1: 'for opt in optimizers: opt.step()'
        (r'(\n(\s+))(for opt(?:imizer)? in optimizers:\s*\n\s+opt(?:imizer)?\.step\(\))', 
         lambda m: PATCH_CODE.replace('        ', m.group(2)) + m.group(1) + m.group(3)),
        # Pattern 2: 'optimizer.step()' standalone
        (r'(\n(\s+))(optimizer\.step\(\))',
         lambda m: PATCH_CODE.replace('        ', m.group(2)) + m.group(1) + m.group(3)),
        # Pattern 3: 'for o in optimizers: o.step()'
        (r'(\n(\s+))(for o in optimizers:\s*\n\s+o\.step\(\))',
         lambda m: PATCH_CODE.replace('        ', m.group(2)) + m.group(1) + m.group(3)),
    ]
    
    new_txt = txt
    for pat, repl in patterns:
        m = re.search(pat, new_txt)
        if m:
            new_txt = re.sub(pat, repl, new_txt, count=1)
            print(f"Patched at pattern: {pat[:60]}...")
            break
    
    if new_txt == txt:
        print("ERROR: Could not find optimizer.step() in train.py.")
        print("Manual patch required. Look for the line where you call:")
        print("    for opt in optimizers: opt.step()")
        print("    OR: optimizer.step()")
        print("And insert this code block BEFORE it:")
        print(PATCH_CODE)
        sys.exit(1)

    # Backup
    BACKUP.write_text(txt)
    print(f"Backup saved to: {BACKUP}")

    TRAIN_PY.write_text(new_txt)
    print(f"Patch applied to: {TRAIN_PY}")
    print("\nVerifying patch is in place:")
    if PATCH_MARKER in TRAIN_PY.read_text():
        print("  OK")
    else:
        print("  FAILED!")
        sys.exit(1)

def revert_patch():
    if BACKUP.exists():
        TRAIN_PY.write_text(BACKUP.read_text())
        BACKUP.unlink()
        print(f"Reverted {TRAIN_PY} from backup.")
    else:
        print(f"No backup found at {BACKUP}.")

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'revert':
        revert_patch()
    else:
        apply_patch()
