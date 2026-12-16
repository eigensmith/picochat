import torch
import torch.nn as nn
import torch.nn.functional as F

from picochat.attention import CausalSelfAttention
from picochat.common import norm


def precompute_rotary_embeddings(seq_len, head_dim, base=100000):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len).float(), inv_freq)
    return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)

    def forward(self, x, cos_sin):
        x = x + self.attn(norm(x), cos_sin)
        x = x + self.mlp(norm(x))
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        cos, sin = precompute_rotary_embeddings(config.sequence_len, config.n_embd // config.n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.lm_head.weight, std=0.001)
        for block in self.blocks:
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.zeros_(block.mlp.c_proj.weight)

    def flops_per_token(self):
        """Training FLOPs per token (forward+backward), the PaLM/nanochat convention.
        Every weight in a matmul costs 2 FLOPs forward and 4 backward = 6; embedding lookup (wte) costs ~0.
        Attention's QK^T and attn@V are matmuls without weights: 12 * n_embd * seq_len per layer."""
        c = self.config
        matmul_params = sum(p.numel() for n, p in self.named_parameters() if p.ndim == 2 and not n.startswith("wte"))
        return 6 * matmul_params + 12 * c.n_layer * c.n_embd * c.sequence_len

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cos.size(1)
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        x = norm(self.wte(idx))
        for block in self.blocks:
            x = block(x, cos_sin)
        logits = self.lm_head(norm(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())