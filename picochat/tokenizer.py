import pickle

BOS = "<|bos|>"

class Tokenizer:
    def __init__(self, enc):
        self.enc = enc
        self.bos_id = enc.encode_single_token(BOS)

    @classmethod
    def load(cls, path="tokenizer/tokenizer.pkl"):
        with open(path, "rb") as f:
            return cls(pickle.load(f))

    @property
    def vocab_size(self):
        return self.enc.n_vocab

    def encode(self, text):
        return [self.bos_id] + self.enc.encode_ordinary(text)

    def decode(self, ids):
        return self.enc.decode(ids)