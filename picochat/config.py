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
    batch_size: int = 32
    step_size: int = 2 ** 19
    total_toks: int = 2 ** 30