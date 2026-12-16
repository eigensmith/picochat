"""Experiment tracking: one folder per run, runs/<name>/config.json + metrics.jsonl.

metrics.jsonl has one JSON object per line, each with a "kind":
  train : step, tokens, flops, time, loss, lr, gnorm, tok_s
  val   : step, tokens, flops, time, val_loss
  diag  : step, tokens, flops, time, grad_norm {group: x}, update_ratio {group: x}
"""
import json
import os
import time
from collections import defaultdict


class Run:
    def __init__(self, name, **configs):
        self.dir = os.path.join("runs", name)
        os.makedirs(self.dir, exist_ok=False)
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(configs, f, indent=2)
        self.f = open(os.path.join(self.dir, "metrics.jsonl"), "a")
        self.t0 = time.time()

    def log(self, kind, **metrics):
        self.f.write(json.dumps({"kind": kind, "time": time.time() - self.t0, **metrics}) + "\n")
        self.f.flush()


def group_of(param_name):
    """'blocks.3.attn.qkv.weight' -> 'blocks.3';  'wte.weight' -> 'wte';  'lm_head.weight' -> 'lm_head'."""
    parts = param_name.split(".")
    return ".".join(parts[:2]) if parts[0] == "blocks" else parts[0]


def grad_norms(model):
    """Per-group L2 norm of the gradients. Call after backward(), before clipping."""
    sq = defaultdict(float)
    for n, p in model.named_parameters():
        if p.grad is not None:
            sq[group_of(n)] += p.grad.float().pow(2).sum().item()
    return {g: v ** 0.5 for g, v in sq.items()}


def snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def update_ratios(model, before):
    """Per-group ||w_after - w_before|| / ||w_before||: how big one optimizer step is relative to the weights."""
    d, w = defaultdict(float), defaultdict(float)
    for n, p in model.named_parameters():
        g = group_of(n)
        d[g] += (p.detach() - before[n]).float().pow(2).sum().item()
        w[g] += before[n].float().pow(2).sum().item()
    return {g: (d[g] / max(w[g], 1e-30)) ** 0.5 for g in d}
