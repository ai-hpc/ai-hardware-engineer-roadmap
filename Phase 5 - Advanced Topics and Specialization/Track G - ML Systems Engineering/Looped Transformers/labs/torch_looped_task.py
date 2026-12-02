"""Pointer chasing: does a looped transformer extrapolate to more hops by running more loops?

OPTIONAL (needs PyTorch). Each example is a random permutation π of n nodes,
given as n edge tokens (i → π(i)), plus a query token for a start node s. The
target is π^k(s). The looped model runs its shared block k times (one loop per
hop) and is trained on k ≤ train_hops; it is then tested on larger k with
k loops. The baseline is an unlooped stack of train_hops distinct layers that
receives k as an input token. Results are printed and saved as JSON.

    python torch_looped_task.py --steps 3000 --out results_task.json      # CPU, a few minutes
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_batch(batch: int, n: int, hops: torch.Tensor, gen: torch.Generator):
    perm = torch.stack([torch.randperm(n, generator=gen) for _ in range(batch)])       # (B, n): i -> perm[i]
    start = torch.randint(0, n, (batch,), generator=gen)
    node = start.clone()
    for step in range(int(hops.max())):
        active = hops > step
        node = torch.where(active, perm[torch.arange(batch), node], node)
    return perm, start, node


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class Model(nn.Module):
    """looped=True: one block run `loops` times with input injection; otherwise `depth` distinct blocks."""

    def __init__(self, n: int, d: int, heads: int, looped: bool, depth: int, max_hops: int):
        super().__init__()
        self.looped = looped
        self.src, self.dst = nn.Embedding(n, d), nn.Embedding(n, d)
        self.query, self.hop = nn.Embedding(n, d), nn.Embedding(max_hops + 1, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(1 if looped else depth)])
        self.loop_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n)

    def forward(self, perm, start, hops: int):
        b, n = perm.shape
        idx = torch.arange(n).expand(b, n)
        query = self.query(start)
        if not self.looped:
            query = query + self.hop(torch.full((b,), hops))
        x0 = torch.cat([self.src(idx) + self.dst(perm), query[:, None]], dim=1)
        x = x0
        if self.looped:
            for _ in range(hops):
                x = self.blocks[0](self.loop_norm(x + x0))
        else:
            for block in self.blocks:
                x = block(x)
        return self.head(x[:, -1])


def train(model, args, gen, looped: bool):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    for step in range(args.steps):
        k = int(torch.randint(1, args.train_hops + 1, (1,), generator=gen))
        perm, start, target = make_batch(args.batch, args.n, torch.full((args.batch,), k), gen)
        loss = F.cross_entropy(model(perm, start, k), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, args.steps // 5) == 0:
            print(f"  {'looped' if looped else 'stack '} step {step:5d} loss {loss.item():.3f}", flush=True)


@torch.no_grad()
def evaluate(model, args, gen, hops: int, samples: int = 2000) -> float:
    perm, start, target = make_batch(samples, args.n, torch.full((samples,), hops), gen)
    return (model(perm, start, hops).argmax(-1) == target).float().mean().item()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--train-hops", type=int, default=4)
    p.add_argument("--test-hops", type=int, default=8)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    results = {"config": vars(args), "torch": torch.__version__, "python": platform.python_version(),
               "cpu": platform.processor() or platform.machine(), "models": {}}
    for looped in (True, False):
        gen = torch.Generator().manual_seed(args.seed + (0 if looped else 1))
        model = Model(args.n, args.d, args.heads, looped, args.train_hops, args.test_hops)
        t0 = time.time()
        train(model, args, gen, looped)
        eval_gen = torch.Generator().manual_seed(10_000 + args.seed)
        name = "looped_1_block" if looped else f"stack_{args.train_hops}_blocks"
        hops = range(1, args.test_hops + 1) if looped else range(1, args.train_hops + 1)
        results["models"][name] = {
            "parameters": sum(t.numel() for t in model.parameters()),
            "train_seconds": round(time.time() - t0, 1),
            "accuracy_by_hops": {k: round(evaluate(model, args, eval_gen, k), 4) for k in hops}}
        print(name, json.dumps(results["models"][name]), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
    return results


if __name__ == "__main__":
    main()
