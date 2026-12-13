import torch
import math
import time
from dataclasses import asdict

from picochat.model import GPT
from picochat.config import GPTConfig, TrainConfig
from picochat.data import Docs, get_batches
from picochat.tokenizer import Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
config = GPTConfig()
t_config = TrainConfig()
tokenizer = Tokenizer.load()

assert tokenizer.vocab_size <= config.vocab_size, "model vocab smaller than tokenizer"

train_docs = Docs("data/TinyStoriesV2-GPT4-train.txt")

# Viewing the head of the dataset
# i=0
# for doc in train_docs:
#     print(tokenizer.decode(tokenizer.encode(doc)))
#     print("-" * 30)
#     i+=1
#     if i==5:
#        break

# from itertools import batched

# total_tokens = sum(
#     sum(len(ids) + 1 for ids in tokenizer.enc.encode_ordinary_batch(list(batch)))
#     for batch in batched(train_docs, 1024)
# )
# print(f"Total tokens: {total_tokens:,}")

model = GPT(config).to(device)
optim = torch.optim.AdamW(model.parameters(), lr=t_config.lr, betas= (0.9, 0.95), weight_decay=t_config.weight_decay)
val_docs = Docs("data/TinyStoriesV2-GPT4-valid.txt")

batch_iter = get_batches(train_docs, tokenizer, t_config.batch_size, config.sequence_len)

tokens_per_micro = t_config.batch_size * config.sequence_len

assert t_config.step_size % tokens_per_micro == 0, "step_size must be a multiple of batch_size * sequence_len   "

accum_steps = t_config.step_size // (t_config.batch_size * config.sequence_len)
num_steps = math.ceil(t_config.total_toks / t_config.step_size)

def get_lr(step):
    w = t_config.warmup_steps
    if step < w:
        return t_config.lr * (step + 1) / w
    frac = (step - w) / max(1, num_steps - w)
    return t_config.lr * (1 - 0.9 * frac) 

@torch.no_grad()
def evaluate():
    model.eval()
    it = get_batches(val_docs, tokenizer, t_config.batch_size, config.sequence_len)
    total = 0.0
    for _ in range(t_config.eval_batches):
        x, y = next(it)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            total += model(x, y).item()
    model.train()
    return total / t_config.eval_batches


def save(step, path="picochat_base.pt"):
    torch.save({"model": model.state_dict(), "optimizer": optim.state_dict(),
                "config": asdict(config), "train_config": asdict(t_config),
                "step": step}, path)


print(f"{num_steps} steps, {accum_steps} micro-steps each, "
      f"{t_config.step_size:,} tokens/step, {num_steps * t_config.step_size:,} tokens total")
model.train()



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
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t_config.grad_clip)
    optim.step()
    optim.zero_grad(set_to_none=True)

    last = step + 1 == num_steps
    if step % 10 == 0 or last:
        dt = time.time() - t0
        print(f"step {step + 1}/{num_steps} loss {total:.4f} lr {lr:.2e} "
              f"gnorm {grad_norm:.2f} {t_config.step_size / dt:,.0f} tok/s")
    if (step + 1) % t_config.eval_every == 0 or last:
        print(f"  val loss {evaluate():.4f}")
    if (step + 1) % t_config.save_every == 0 or last:
        save(step + 1)