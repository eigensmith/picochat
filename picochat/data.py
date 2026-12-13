import torch

SEP = "<|endoftext|>"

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
    def __init__(self, path, read_size=1 << 20):
        self.path, self.read_size = path, read_size

    def __iter__(self):
        buf = ""
        with open(self.path, encoding="utf-8") as f:
            while chunk := f.read(self.read_size):
                buf += chunk
                *done, buf = buf.split(SEP)
                for doc in done:
                    if doc.strip():
                        yield doc.strip()
        if buf.strip():
            yield buf.strip()