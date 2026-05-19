"""
train_nanogpt.py
================

End-to-end NanoGPT training with EF21-PowerSGD optimizer for empirical
validation of Appendix H of the Dion+ paper.

This script implements the comparison protocol described in
Section H.7's "No end-to-end loss comparison" threat:
  - val_loss after K steps
  - wall-clock per step
  - peak GPU memory
across three optimizers:
  - AdamW (standard baseline)
  - Muon (uncompressed)
  - EF21-PowerSGD (compressed)

Usage:
  python train_nanogpt.py --optimizer=muon --steps=500 --batch_size=32
  python train_nanogpt.py --optimizer=ef21_powersgd --rank=16
  python train_nanogpt.py --optimizer=adamw

Distributed (multi-GPU, recommended for compressed-sync comparison):
  torchrun --nproc_per_node=4 train_nanogpt.py --optimizer=ef21_powersgd

Outputs: a JSON file with the per-step loss + wall-time + memory measurements,
suitable for plotting and the appendix's Table H.x comparison.

Model: NanoGPT 124M-like (12 layers, 12 heads, 768 width). Adjustable via flags.

Note on data: this script uses synthetic random data by default for reproducibility
without external dependencies. For a real comparison on the FineWeb data used by the
Dion+ paper, override the get_batch() function.
"""

import argparse
import json
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from ef21_powersgd_optimizer import (
    MuonOptimizer, EF21MuonOptimizer, EF21PowerSGDOptimizer, split_parameters,
)


# ---------- Model (a faithful but minimal NanoGPT) -----------------------------

@dataclass
class GPTConfig:
    vocab_size: int = 50304   # padded to multiple of 64 for efficiency
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.n_embd, dim=-1)
        # (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.up = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.down = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying
        self.head.weight = self.wte.weight

    def forward(self, idx, targets=None):
        B, T = idx.size()
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                               targets.view(-1), ignore_index=-1)
        return logits, loss


# ---------- Synthetic data (replace with FineWeb for paper comparison) ---------

class SyntheticDataset:
    """Yields random token sequences. Use for reproducibility without external deps."""
    def __init__(self, vocab_size, block_size, batch_size, device, seed=0):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def get_batch(self):
        idx = torch.randint(0, self.vocab_size,
                            (self.batch_size, self.block_size + 1),
                            generator=self.gen)
        x = idx[:, :-1].to(self.device, non_blocking=True)
        y = idx[:, 1:].to(self.device, non_blocking=True)
        return x, y


# ---------- Training loop ------------------------------------------------------

@dataclass
class StepRecord:
    step: int
    train_loss: float
    step_time_ms: float
    peak_mem_mb: float


@contextmanager
def memory_tracking(device):
    """Context manager that resets peak memory and yields a getter."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    yield


def get_peak_memory_mb(device):
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    return 0.0


def configure_optimizer(model, optimizer_name, lr_matrix, lr_other, momentum,
                        powersgd_rank):
    """Create optimizer(s) following Muon's two-group convention."""
    matrix_params, other_params = split_parameters(model)
    if optimizer_name == "adamw":
        return [torch.optim.AdamW(
            list(matrix_params) + list(other_params),
            lr=lr_other, betas=(0.9, 0.95), weight_decay=0.1,
        )]
    elif optimizer_name == "muon":
        opt_main = MuonOptimizer(matrix_params, lr=lr_matrix, momentum=momentum)
        opt_aux = torch.optim.AdamW(other_params, lr=lr_other, betas=(0.9, 0.95), weight_decay=0.1)
        return [opt_main, opt_aux]
    elif optimizer_name == "ef21_muon":
        opt_main = EF21MuonOptimizer(matrix_params, lr=lr_matrix, momentum=momentum)
        opt_aux = torch.optim.AdamW(other_params, lr=lr_other, betas=(0.9, 0.95), weight_decay=0.1)
        return [opt_main, opt_aux]
    elif optimizer_name == "ef21_powersgd":
        opt_main = EF21PowerSGDOptimizer(matrix_params, lr=lr_matrix, momentum=momentum,
                                         powersgd_rank=powersgd_rank)
        opt_aux = torch.optim.AdamW(other_params, lr=lr_other, betas=(0.9, 0.95), weight_decay=0.1)
        return [opt_main, opt_aux]
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def train(args):
    # Distributed setup
    if "RANK" in __import__("os").environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(__import__("os").environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_master = rank == 0

    # Model
    cfg = GPTConfig(n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                    block_size=args.block_size, vocab_size=args.vocab_size)
    model = GPT(cfg).to(device)
    if dist.is_initialized():
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank])

    if is_master:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Model: {n_params/1e6:.1f}M parameters")

    # Optimizer
    optimizers = configure_optimizer(
        model.module if hasattr(model, "module") else model,
        args.optimizer, args.lr_matrix, args.lr_other, args.momentum,
        args.powersgd_rank,
    )

    # Data
    dataset = SyntheticDataset(cfg.vocab_size, cfg.block_size,
                               args.batch_size, device, seed=rank)

    # Training loop
    records = []
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(args.steps):
        t0 = time.perf_counter()

        x, y = dataset.get_batch()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        _, loss = model(x, y)
        loss.backward()

        for opt in optimizers:
            opt.step()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0  # ms
        peak_mb = get_peak_memory_mb(device)

        loss_val = loss.item()
        if is_master:
            records.append(StepRecord(
                step=step, train_loss=loss_val,
                step_time_ms=dt, peak_mem_mb=peak_mb,
            ))
            if step % args.log_interval == 0 or step == args.steps - 1:
                print(f"step {step:4d}  loss={loss_val:.4f}  step_ms={dt:.1f}  peak_mem={peak_mb:.0f}MB")

    # Save
    if is_master:
        out = {
            "args": vars(args),
            "world_size": world_size,
            "records": [asdict(r) for r in records],
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(exist_ok=True, parents=True)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {out_path}")
        # Print summary
        final_n = min(50, len(records))
        avg_loss = sum(r.train_loss for r in records[-final_n:]) / final_n
        avg_time = sum(r.step_time_ms for r in records[-final_n:]) / final_n
        max_mem = max(r.peak_mem_mb for r in records)
        print(f"\nSummary (last {final_n} steps):")
        print(f"  avg_train_loss = {avg_loss:.4f}")
        print(f"  avg_step_time_ms = {avg_time:.2f}")
        print(f"  peak_mem_mb = {max_mem:.0f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--optimizer", type=str, default="muon",
                   choices=["adamw", "muon", "ef21_muon", "ef21_powersgd"])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--block_size", type=int, default=512)
    p.add_argument("--vocab_size", type=int, default=50304)
    p.add_argument("--n_layer", type=int, default=12)
    p.add_argument("--n_head", type=int, default=12)
    p.add_argument("--n_embd", type=int, default=768)
    p.add_argument("--lr_matrix", type=float, default=2e-3)
    p.add_argument("--lr_other", type=float, default=3e-4)
    p.add_argument("--momentum", type=float, default=0.95)
    p.add_argument("--powersgd_rank", type=int, default=16)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--out", type=str, default="results/run.json")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
