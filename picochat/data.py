import torch
import pyarrow.parquet as pq

def get_batches(docs, tokenizer, batch_size, seq_len):
    need = batch_size * seq_len + 1
    buf = []
    while True:
        for doc in docs:
            buf.extend(tokenizer.encode(doc))
            while len(buf) >= need:
                chunk = torch.tensor(buf[:need])
                buf = buf[need - 1:]
                x = chunk[:-1].view(batch_size, seq_len)
                y = chunk[1:].view(batch_size, seq_len)
                yield x, y

class Docs:
    """Iterates the 'text' column of parquet files, one document at a time (re-iterable)."""
    def __init__(self, paths):
        self.paths = paths

    def __iter__(self):
        for path in self.paths:
            pf = pq.ParquetFile(path)
            for i in range(pf.num_row_groups):
                yield from pf.read_row_group(i, columns=["text"]).column("text").to_pylist()
