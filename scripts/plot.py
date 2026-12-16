"""Plot runs written by scripts/train.py.

  python scripts/plot.py runs/a runs/b            # compare runs  -> plots/compare.png
  python scripts/plot.py runs/a --diag            # per-layer heatmaps for the first run -> plots/<run>_diag.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def load(run_dir):
    recs = {"train": [], "val": [], "diag": []}
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            recs[r["kind"]].append(r)
    return recs


def col(recs, key):
    return np.array([r[key] for r in recs], dtype=float)


def smooth(y, k=10):
    """Trailing moving average (window k) so the noisy per-step train loss is readable."""
    c = np.cumsum(np.insert(y, 0, 0.0))
    idx = np.arange(1, len(y) + 1)
    lo = np.maximum(idx - k, 0)
    return (c[idx] - c[lo]) / (idx - lo)


XAXIS = {"tokens": (1e6, "tokens seen (millions)"), "time": (60.0, "wall time (minutes)"), "flops": (1.0, "training FLOPs")}


def label_ends(ax, ends):
    """Direct-label line ends, pushing labels apart vertically so they never overlap."""
    lo, hi = ax.get_ylim()
    gap = 0.06 * (hi - lo)
    placed = []
    for y, name in sorted(ends):
        y = max(y, placed[-1][0] + gap) if placed else y
        placed.append((y, name))
    shift = (sum(y0 for y0, _ in ends) / len(ends) - sum(y for y, _ in placed) / len(placed))  # re-center the stack
    for y, name in placed:
        ax.annotate(name, (ax.get_xlim()[1], y + shift), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK, annotation_clip=False)


def compare(run_dirs, out):
    runs = [(os.path.basename(os.path.normpath(d)), load(d)) for d in run_dirs]
    colors = {name: SERIES[i % len(SERIES)] for i, (name, _) in enumerate(runs)}
    fig, axes = plt.subplots(3, 2, figsize=(11, 11))
    panels = [
        (axes[0, 0], "val", "tokens", "val_loss", "Validation loss vs tokens", None, False, None),
        (axes[0, 1], "val", "flops", "val_loss", "Validation loss vs compute (log x)", None, True, None),
        (axes[1, 0], "val", "time", "val_loss", "Validation loss vs wall time", None, False, None),
        (axes[1, 1], "train", "tokens", "loss", "Train loss vs tokens (10-point moving avg)", None, False, smooth),
        (axes[2, 0], "train", "tokens", "gnorm", "Gradient norm (before clipping)", None, False, None),
        (axes[2, 1], "train", "tokens", "tok_s", "Throughput", None, False, None),
    ]
    for ax, kind, xk, yk, title, xlabel, logx, fn in panels:
        scale, xlabel = XAXIS[xk]
        ends = []
        for name, recs in runs:
            r = recs[kind]
            if kind == "val":
                r = [x for x in r if x["step"] > 0]
            if not r:
                continue
            x, y = col(r, xk) / scale, col(r, yk)
            if fn:
                y = fn(y)
            ax.plot(x, y, color=colors[name], linewidth=2)
            ends.append((y[-1], name))
        if ax is axes[0, 0] and 2 <= len(runs) <= 4 and ends:
            label_ends(ax, ends)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        if logx:
            ax.set_xscale("log")
    axes[2, 1].set_ylabel("tokens / second")
    axes[0, 0].set_ylabel("val loss")
    axes[0, 1].set_ylabel("val loss")
    axes[1, 0].set_ylabel("val loss")
    axes[1, 1].set_ylabel("train loss")
    axes[2, 0].set_ylabel("global grad norm")
    if len(runs) >= 2:
        handles = [plt.Line2D([], [], color=colors[n], linewidth=2) for n, _ in runs]
        fig.legend(handles, [n for n, _ in runs], loc="upper right", frameon=False, ncol=min(len(runs), 4))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out)


def order(groups):
    """wte, blocks.0 .. blocks.N-1, lm_head"""
    blocks = sorted((g for g in groups if g.startswith("blocks.")), key=lambda g: int(g.split(".")[1]))
    return [g for g in ("wte",) if g in groups] + blocks + [g for g in ("lm_head",) if g in groups]


def diag(run_dir, out):
    name = os.path.basename(os.path.normpath(run_dir))
    recs = load(run_dir)["diag"]
    groups = order(recs[0]["grad_norm"])
    tokens = col(recs, "tokens") / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, title in [(axes[0], "grad_norm", "Gradient norm per layer"),
                           (axes[1], "update_ratio", "Update / weight ratio per layer")]:
        m = np.array([[r[key].get(g, np.nan) for r in recs] for g in groups])
        im = ax.imshow(np.log10(np.maximum(m, 1e-12)), aspect="auto", cmap="Blues", origin="upper",
                       extent=(tokens[0], tokens[-1], len(groups) - 0.5, -0.5))
        ax.set_yticks(range(len(groups)), groups)
        ax.set_xlabel("tokens seen (millions)")
        ax.set_title(title)
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="log10")
    fig.suptitle(name, x=0.01, ha="left", color=INK2, fontsize=10)
    fig.tight_layout()
    out = out or f"plots/{name}_diag.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--diag", action="store_true", help="per-layer heatmaps for the first run")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.diag:
        diag(args.runs[0], args.out)
    else:
        compare(args.runs, args.out or "plots/compare.png")
