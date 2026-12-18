import argparse
from dataclasses import dataclass, fields

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 65536
    n_layer: int = 12
    n_head: int = 6
    n_embd: int = 768
    dropout: float = 0.0

@dataclass
class TrainConfig:
    seed: int = 0
    device_batch_size: int = 8
    step_size: int = 2**17
    total_toks: int = 1_700_000_000
    lr: float = 6e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batches: int = 160
    save_every: int = 1000
    log_every: int = 10
    diag_every: int = 50
    peak_tflops: float = 155.0

@dataclass
class DataConfig:
    src: str = "data/fineweb-edu"
    out: str = "data/tokens"
    val_tokens: int = 2_700_000
    test_tokens: int = 10_000_000
    train_toks_limit: int = None
    doc_batch: int = 2000

def parse_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="run name -> runs/<name>/ (default: timestamp)")
    for cls in (GPTConfig, TrainConfig, DataConfig):
        for f in fields(cls):
            parser.add_argument(f"--{f.name}", type=f.type, default=None)
    args = parser.parse_args()
    def given(cls):
        return {f.name: getattr(args, f.name) for f in fields(cls) if getattr(args, f.name) is not None}
    typed = dict(model=given(GPTConfig), train=given(TrainConfig), data=given(DataConfig))
    return GPTConfig(**typed["model"]), TrainConfig(**typed["train"]), DataConfig(**typed["data"]), args.run, typed
