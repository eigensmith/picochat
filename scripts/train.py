import json
import os
import sys
import torch
import math
import time
from dataclasses import asdict
from datetime import datetime

from picochat.model import GPT
from picochat.config import parse_cli, GPTConfig, TrainConfig, DataConfig
from picochat.data import Tokens, get_batches
from picochat.tokenizer import Tokenizer, file_sha256
from picochat.tracking import Run, grad_norms, snapshot, update_ratios

device = "cuda" if torch.cuda.is_available() else "cpu"
config, t_config, d_config, run_name, typed = parse_cli()
ckpt = None


if run_name and os.path.exists(f"runs/{run_name}/ckpt.pt"):
    ckpt = torch.load(f"runs/{run_name}/ckpt.pt", map_location=device, weights_only=True)
    saved_json = json.load(open(f"runs/{run_name}/config.json"))
    diff = {f"{k}.{n}": (v, saved_json[k][n]) for k in typed for n, v in typed[k].items() if v != saved_json[k][n]}
    assert not diff, f"flags differ from run '{run_name}' (typed vs saved): {diff}. Use a new --run name, or drop the differing flags to continue it."
    config, t_config, d_config = GPTConfig(**saved_json["model"]), TrainConfig(**saved_json["train"]), DataConfig(**saved_json["data"])
    if ckpt["step"] >= math.ceil(t_config.total_toks / t_config.step_size):
        sys.exit(f"run '{run_name}' already finished (step {ckpt['step']}); nothing to do")
start_step = ckpt["step"] if ckpt else 0
tokenizer = Tokenizer.load()


assert tokenizer.vocab_size <= config.vocab_size, "model vocab smaller than tokenizer"

meta = json.load(open(f"{d_config.out}/meta.json"))
assert meta["tokenizer_sha256"] == file_sha256(), f"{d_config.out} was built with a different tokenizer: rerun scripts/prepare_data.py"
train_tokens, val_tokens = Tokens(f"{d_config.out}/train.bin"), Tokens(f"{d_config.out}/val.bin")

# Create the run folder only after the checks above, so a failed start leaves nothing behind.
run = Run(run_name or datetime.now().strftime("run-%Y%m%d-%H%M%S"), resume_step=start_step if ckpt else None,
          model=asdict(config), train=asdict(t_config), data=asdict(d_config))

# Viewing the head of the dataset
# print(tokenizer.decode(train_tokens.data[:1000].tolist()))

torch.manual_seed(t_config.seed)
model = GPT(config).to(device)
optim = torch.optim.AdamW(model.parameters(), lr=t_config.lr, betas= (0.9, 0.95), weight_decay=t_config.weight_decay, fused=(device == "cuda"))
if ckpt:
    model.load_state_dict(ckpt["model"])
    optim.load_state_dict(ckpt["optimizer"])


tokens_per_micro = t_config.device_batch_size * config.sequence_len
assert t_config.step_size % tokens_per_micro == 0, "step_size must be a multiple of device_batch_size * sequence_len"
accum_steps = t_config.step_size // (t_config.device_batch_size * config.sequence_len)
batch_iter = get_batches(train_tokens, t_config.device_batch_size, config.sequence_len, start=start_step * accum_steps)
num_steps = math.ceil(t_config.total_toks / t_config.step_size)
flops_per_token = model.flops_per_token()
if num_steps * t_config.step_size > meta["train_tokens"]:
    print(f"WARNING: training needs {num_steps * t_config.step_size:,} tokens but train.bin has {meta['train_tokens']:,}: the data will repeat")
assert val_tokens.n_batches(t_config.device_batch_size, config.sequence_len) >= t_config.eval_batches, "val.bin is too small for eval_batches"


def get_lr(step):
    w = t_config.warmup_steps
    if step < w:
        return t_config.lr * (step + 1) / w
    frac = (step - w) / max(1, num_steps - w)
    return t_config.lr * (1 - 0.9 * frac)


@torch.no_grad()
def evaluate():
    model.eval()
    it = get_batches(val_tokens, t_config.device_batch_size, config.sequence_len)
    total = 0.0
    for _ in range(t_config.eval_batches):
        x, y = next(it)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            total += model(x, y).item()
    model.train()
    return total / t_config.eval_batches


def save(step, path=None):
    path = path or f"{run.dir}/ckpt.pt"
    torch.save({"model": model.state_dict(), "optimizer": optim.state_dict(),
                "config": asdict(config), "train_config": asdict(t_config),
                "step": step}, path + ".tmp")
    os.replace(path + ".tmp", path)


def where(step):
    """Position in training after `step` optimizer steps: step count, tokens seen, cumulative FLOPs."""
    tokens = step * t_config.step_size
    return dict(step=step, tokens=tokens, flops=tokens * flops_per_token)


print(f"{num_steps} steps, {accum_steps} micro-steps each, "
      f"{t_config.step_size:,} tokens/step, {num_steps * t_config.step_size:,} tokens total, "
      f"{flops_per_token * num_steps * t_config.step_size:.2e} FLOPs total")
n_body = model.num_params(exclude_embeddings=True)
print(f"{model.num_params():,} params total, {n_body:,} without embeddings; "
      f"{num_steps * t_config.step_size / n_body:.1f} tokens per non-embedding param")
model.train()


if ckpt:
    print(f"resumed {run_name} at step {start_step}/{num_steps}")
else:
    val = evaluate()
    run.log("val", **where(0), val_loss=val)
    print(f"  val loss {val:.4f}  (step 0; random init should be near ln(vocab) = {math.log(config.vocab_size):.2f})")


if device == "cuda":
    torch.cuda.synchronize()
t_last, step_last = time.time(), start_step


for step in range(start_step, num_steps):
    lr = get_lr(step)
    for group in optim.param_groups:
        group["lr"] = lr
    total = torch.zeros((), device=device)
    for _ in range(accum_steps):
        x, y = next(batch_iter)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            loss = model(x, y)
        (loss / accum_steps).backward()
        total += loss.detach() / accum_steps


    diag = step % t_config.diag_every == 0
    if diag:
        layer_gnorm = grad_norms(model)
        before = snapshot(model)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t_config.grad_clip)
    optim.step()
    optim.zero_grad(set_to_none=True)
    pos = where(step + 1)
    if diag:
        run.log("diag", **pos, grad_norm=layer_gnorm, update_ratio=update_ratios(model, before))
        del before


    last = step + 1 == num_steps
    if step % t_config.log_every == 0 or last:
        total = total.item()
        now = time.time()
        tok_s = (step + 1 - step_last) * t_config.step_size / (now - t_last)
        t_last, step_last = now, step + 1
        mfu = tok_s * flops_per_token / (t_config.peak_tflops * 1e12)
        peak_gb = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
        run.log("train", **pos, loss=total, lr=lr, gnorm=grad_norm.item(), tok_s=tok_s, mfu=mfu, peak_gb=peak_gb)
        print(f"step {step + 1}/{num_steps} loss {total:.4f} lr {lr:.2e} "
              f"gnorm {grad_norm:.2f} {tok_s:,.0f} tok/s mfu {mfu:.1%} peak {peak_gb:.1f}GB")
        

    slow = False
    if (step + 1) % t_config.eval_every == 0 or last:
        val = evaluate()
        run.log("val", **pos, val_loss=val)
        print(f"  val loss {val:.4f}")
        slow = True
    if (step + 1) % t_config.save_every == 0 or last:
        save(step + 1)
        slow = True
    if slow:
        t_last, step_last = time.time(), step + 1
