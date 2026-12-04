import torch
from picochat.config import GPTConfig
from picochat.model import GPT

def test_forward_and_backward():
    config = GPTConfig(n_layer=2, n_embd=96, n_head=6)
    model = GPT(config)
    idx = torch.randint(0, config.vocab_size, (2, 16))
    assert model(idx).shape == (2, 16, config.vocab_size)
    loss = model(idx, targets=idx)
    loss.backward()
    assert torch.isfinite(loss)