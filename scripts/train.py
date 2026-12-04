import torch
import math
from dataclasses import asdict

from picochat.model import GPT
from picochat.config import GPTConfig, TrainConfig
from picochat.data import get_batches
from picochat.tokenizer import Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
config = GPTConfig()
t_config = TrainConfig()
tokenizer = Tokenizer.load()
model = GPT(config).to(device)
optim = torch.optim.AdamW(model.parameters(), lr=3e-4)

docs = ["Lorem ipsum"]
batch_iter = get_batches(docs, tokenizer, t_config.batch_size, config.sequence_len)

accum_steps = t_config.step_size // (t_config.batch_size * config.sequence_len)
num_steps = math.ceil(t_config.total_toks / t_config.step_size)

for step in range(num_steps):
    total = 0.0
    for _ in range(accum_steps):
        x, y = next(batch_iter)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            loss = model(x, y)
        (loss / accum_steps).backward()
        total += loss.item() / accum_steps
    optim.step()
    optim.zero_grad(set_to_none=True)
    print(f"step {step + 1}/{num_steps} loss {total:.4f}")

torch.save({"model": model.state_dict(), "optimizer": optim.state_dict(),
            "config": asdict(config)}, "picochat_base.pt")