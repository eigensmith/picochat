import itertools

import numpy as np
import torch

from picochat.data import Tokens, get_batches


def make_tokens(tmp_path, n=1000):
    path = tmp_path / "t.bin"
    np.arange(n, dtype=np.uint16).tofile(path)      # token i has id i, so every batch is easy to predict
    return Tokens(path)


def test_batch_contents(tmp_path):
    t = make_tokens(tmp_path)
    x, y = t.batch(2, batch_size=4, seq_len=8)      # batch 2 starts at token 2 * 4 * 8 = 64
    assert x.shape == y.shape == (4, 8)
    assert x[0, 0] == 64 and x[-1, -1] == 64 + 31
    assert torch.equal(y, x + 1)                    # targets are the inputs shifted by one token


def test_wraps_around(tmp_path):
    t = make_tokens(tmp_path)
    n = t.n_batches(4, 8)                           # (1000 - 1) // 32 = 31 full batches
    assert n == 31
    assert torch.equal(t.batch(n, 4, 8)[0], t.batch(0, 4, 8)[0])


def test_resume_matches_stream(tmp_path):
    t = make_tokens(tmp_path)
    stream = list(itertools.islice(get_batches(t, 4, 8), 10))
    resumed = next(get_batches(t, 4, 8, start=6))
    assert torch.equal(resumed[0], stream[6][0]) and torch.equal(resumed[1], stream[6][1])
