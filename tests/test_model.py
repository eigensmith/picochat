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

def tiny():
    return GPTConfig(n_layer=2, n_embd=96, n_head=6, sequence_len=32, vocab_size=512, dropout=0.0)

def test_num_params():
    model = GPT(tiny())
    assert model.num_params() == sum(p.numel() for p in model.parameters())
    assert model.num_params() - model.num_params(exclude_embeddings=True) == 2 * 512 * 96

def test_generate():
    torch.manual_seed(0)
    model = GPT(tiny())
    model.train()
    prompt = torch.randint(0, 512, (2, 5))
    out = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=20)
    assert out.shape == (2, 15) and torch.equal(out[:, :5], prompt)
    assert out.min() >= 0 and out.max() < 512
    assert model.training
    greedy = lambda: model.generate(prompt, 10, temperature=0)
    assert torch.equal(greedy(), greedy())
    long = model.generate(torch.randint(0, 512, (1, 40)), 3)
    assert long.shape == (1, 43)

def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    config = tiny()
    model = GPT(config)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "config": config.__dict__, "step": 3}, path)
    loaded = GPT.load(path)
    idx = torch.randint(0, 512, (2, 16))
    assert torch.equal(model(idx), loaded(idx))
    assert loaded.config == config
