from dataclasses import dataclass

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 65536
    n_layer: int = 12
    n_head: int = 6
    n_embd: int = 768
    dropout: float = 0.1

@dataclass
class TrainConfig:
    batch_size: int = 64
    step_size: int = 2**17
    total_toks: int = 530_743_330
    lr: float = 6e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batches: int = 20
    save_every: int = 1000