import itertools

import numpy as np
import pyarrow.parquet as pq
import torch


class Docs:
    """Iterates the 'text' column of parquet files, one document at a time (re-iterable). Used by scripts/prepare_data.py."""
    def __init__(self, paths):
        self.paths = paths

    def __iter__(self):
        for path in self.paths:
            pf = pq.ParquetFile(path)
            for i in range(pf.num_row_groups):
                yield from pf.read_row_group(i, columns=["text"]).column("text").to_pylist()


class Tokens:
    """A flat file of uint16 token ids (written by scripts/prepare_data.py), memory-mapped.
    This is meant to improve efficiency through pre-tokenizing once, over tokenizing for every ablation or resumed run."""
    def __init__(self, path):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")

    def n_batches(self, batch_size, seq_len):
        return (len(self.data) - 1) // (batch_size * seq_len)

    def batch(self, index, batch_size, seq_len):
        n = batch_size * seq_len
        start = (index % self.n_batches(batch_size, seq_len)) * n
        chunk = torch.from_numpy(self.data[start:start + n + 1].astype(np.int64))
        return chunk[:-1].view(batch_size, seq_len), chunk[1:].view(batch_size, seq_len)


def get_batches(tokens, batch_size, seq_len, start=0):
    for index in itertools.count(start):
        yield tokens.batch(index, batch_size, seq_len)
