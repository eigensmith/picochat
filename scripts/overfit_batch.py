"""Test whether the full pipeline is working as expected.
"""

import math
import torch
from glob import glob

from picochat.model import GPT
from picochat.config import GPTConfig, TrainConfig
from picochat.data import Docs, get_batches
from picochat.tokenizer import Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"

config = GPTConfig()
t_config = TrainConfig()
tokenizer = Tokenizer.load()
assert tokenizer.vocab_size <= config.vocab_size

B = t_config.device_batch_size if use_amp else 2
T = config.sequence_len if use_amp else 128
STEPS = 40

train_docs = Docs(sorted(glob("data/fineweb-edu/*.parquet"))[:1])
x, y = next(get_batches(train_docs, tokenizer, B, config.sequence_len))
x, y = x[:B, :T].to(device).contiguous(), y[:B, :T].to(device).contiguous()
print(f"batch: {tuple(x.shape)} = {x.numel():,} tokens, device={device}")

assert torch.equal(x[:, 1:], y[:, :-1]), "targets are not x shifted by 1"

torch.manual_seed(0)
model = GPT(config).to(device)
optim = torch.optim.AdamW(model.parameters(), lr=t_config.lr, betas=(0.9, 0.95), weight_decay=0.0)
model.train()

print(f"expected initial loss ~ ln({config.vocab_size}) = {math.log(config.vocab_size):.3f}")

for step in range(STEPS):
    with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
        loss = model(x, y)
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t_config.grad_clip)
    optim.step()
    optim.zero_grad(set_to_none=True)
    if step % 10 == 0 or step == STEPS - 1:
        print(f"step {step:3d} loss {loss.item():.4f} gnorm {gnorm:.2f}")

final = loss.item()
print("PASS" if final < 0.1 else f"FAIL: final loss {final:.4f} (want < 0.1)")


model.eval()
with torch.no_grad():
    x1 = x[:1].clone()
    x2 = x1.clone()
    t = x1.size(1) // 2
    x2[0, t] = (x2[0, t] + 1) % config.vocab_size

    l1 = model(x1)
    l2 = model(x2)

    before = (l1[:, :t] - l2[:, :t]).abs().max().item()
    after = (l1[:, t:] - l2[:, t:]).abs().max().item()

print(f"max diff before t: {before:.2e}  (must be ~0)")
print(f"max diff at/after t: {after:.2e}  (must be clearly > 0)")
print("CAUSAL OK" if before < 1e-4 and after > 1e-3 else "CHECK MASK")