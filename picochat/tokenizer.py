import hashlib
import pickle

BOS = "<|bos|>"
PATH = "tokenizer/tokenizer.pkl"

def file_sha256(path=PATH):
    """Fingerprint of the tokenizer file. prepare_data.py stores it next to the token files so that a changed tokenizer is noticed."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

class Tokenizer:
    def __init__(self, enc):
        self.enc = enc
        self.bos_id = enc.encode_single_token(BOS)

    @classmethod
    def load(cls, path=PATH):
        with open(path, "rb") as f:
            return cls(pickle.load(f))

    @property
    def vocab_size(self):
        return self.enc.n_vocab

    def encode(self, text):
        return [self.bos_id] + self.enc.encode_ordinary(text)

    def encode_batch(self, texts, num_threads=16):
        return [[self.bos_id] + ids for ids in self.enc.encode_ordinary_batch(texts, num_threads=num_threads)]

    def decode(self, ids):
        return self.enc.decode(ids)
