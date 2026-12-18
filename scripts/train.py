import json
import torch
import math
import time
from dataclasses import asdict
from datetime import datetime

from picochat.model import GPT
from picochat.config import parse_cli
from picochat.data import Tokens, get_batches
from picochat.tokenizer import Tokenizer, file_sha256
from picochat.tracking import Run, grad_norms, snapshot, update_ratios

device = "cuda" if torch.cuda.is_available() else "cpu"
config, t_config, d_config, run_name = parse_cli()
run = Run(run_name or datetime.now().strftime("run-%Y%m%d-%H%M%S"), model=asdict(config), train=asdict(t_config), data=asdict(d_config))
tokenizer = Tokenizer.load()

assert tokenizer.vocab_size <= config.vocab_size, "model vocab smaller than tokenizer"

meta = json.load(open(f"{d_config.out}/meta.json"))
assert meta["tokenizer_sha256"] == file_sha256(), f"{d_config.out} was built with a different tokenizer: rerun scripts/prepare_data.py"
train_tokens, val_tokens = Tokens(f"{d_config.out}/train.bin"), Tokens(f"{d_config.out}/val.bin")

# Viewing the head of the dataset
# print(tokenizer.decode(train_tokens.data[:1000].tolist()))   # documents are separated by <|bos|>

model = GPT(config).to(device)
optim = torch.optim.AdamW(model.parameters(), lr=t_config.lr, betas= (0.9, 0.95), weight_decay=t_config.weight_decay)

batch_iter = get_batches(train_tokens, t_config.device_batch_size, config.sequence_len)
tokens_per_micro = t_config.device_batch_size * config.sequence_len
assert t_config.step_size % tokens_per_micro == 0, "step_size must be a multiple of device_batch_size * sequence_len"
accum_steps = t_config.step_size // (t_config.device_batch_size * config.sequence_len)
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
                "step": step}, path)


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

val = evaluate()
run.log("val", **where(0), val_loss=val)
print(f"  val loss {val:.4f}  (step 0; random init should be near ln(vocab) = {math.log(config.vocab_size):.2f})")

for step in range(num_steps):
    t0= time.time()
    lr = get_lr(step)
    for group in optim.param_groups:
        group["lr"] = lr
    total = 0.0
    for _ in range(accum_steps):
        x, y = next(batch_iter)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            loss = model(x, y)
        (loss / accum_steps).backward()
        total += loss.item() / accum_steps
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
        dt = time.time() - t0
        tok_s = t_config.step_size / dt
        peak_gb = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
        run.log("train", **pos, loss=total, lr=lr, gnorm=grad_norm.item(), tok_s=tok_s, peak_gb=peak_gb)
        print(f"step {step + 1}/{num_steps} loss {total:.4f} lr {lr:.2e} "
              f"gnorm {grad_norm:.2f} {tok_s:,.0f} tok/s peak {peak_gb:.1f}GB")
    if (step + 1) % t_config.eval_every == 0 or last:
        val = evaluate()
        run.log("val", **pos, val_loss=val)
        print(f"  val loss {val:.4f}")
    if (step + 1) % t_config.save_every == 0 or last:
        save(step + 1)