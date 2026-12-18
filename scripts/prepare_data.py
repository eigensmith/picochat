"""Tokenize the parquet files ONCE into flat uint16 files, so training never touches the tokenizer.

  data/fineweb-edu/*.parquet  ->  data/tokens/train.bin  (every parquet file except the last)
                                  data/tokens/val.bin    (first documents of the LAST parquet file: used for decisions)
                                  data/tokens/test.bin   (the next documents of that file: only for the final model)
                                  data/tokens/meta.json  (token counts, tokenizer fingerprint)

Each document is stored as <|bos|> + its tokens, back to back (the same stream the old on-the-fly loader built).
uint16 holds ids 0..65535, so this only works while the tokenizer vocab is <= 65536.
"""
import json
import os
from glob import glob
from itertools import chain

import numpy as np

from picochat.config import parse_cli
from picochat.data import Docs
from picochat.tokenizer import Tokenizer, file_sha256

_, _, args, _ = parse_cli()   # only the data settings matter here (the model/train flags are ignored)

tokenizer = Tokenizer.load()
assert tokenizer.vocab_size <= 2**16, "ids no longer fit in uint16; switch the dtype to uint32 here and in picochat/data.py"

files = sorted(glob(f"{args.src}/*.parquet"))
assert len(files) >= 2, "need at least one training file and the validation file (scripts/download_dataset.py)"
os.makedirs(args.out, exist_ok=True)


def write_tokens(docs, path, limit=None):
    total, batch = 0, []
    with open(path, "wb") as f:
        def flush():
            nonlocal total, batch
            ids = np.fromiter(chain.from_iterable(tokenizer.encode_batch(batch)), dtype=np.uint16)
            ids.tofile(f)
            total += len(ids)
            batch = []
            print(f"  {path}: {total:,} tokens", end="\r", flush=True)
        for doc in docs:
            batch.append(doc)
            if len(batch) == args.doc_batch:
                flush()
                if limit is not None and total >= limit:
                    break
        else:
            if batch:
                flush()
    print()
    return total


def split_docs(docs, val_tokens, test_tokens):
    val, test, n = [], [], 0
    for doc in docs:
        k = len(tokenizer.encode(doc))
        if n < val_tokens:
            val.append(doc)
        elif n < val_tokens + test_tokens:
            test.append(doc)
        else:
            break
        n += k
    return val, test


train_files, held_out_file = files[:-1], files[-1]
print("train files:", [os.path.basename(x) for x in train_files], "| held-out file:", os.path.basename(held_out_file))
n_train = write_tokens(Docs(train_files), f"{args.out}/train.bin", args.train_toks_limit or None)
val_docs, test_docs = split_docs(Docs([held_out_file]), args.val_tokens, args.test_tokens)
n_val = write_tokens(val_docs, f"{args.out}/val.bin")
n_test = write_tokens(test_docs, f"{args.out}/test.bin")

meta = dict(dtype="uint16", vocab_size=tokenizer.vocab_size, bos_id=tokenizer.bos_id,
            train_tokens=n_train, val_tokens=n_val, test_tokens=n_test, n_val_docs=len(val_docs), n_test_docs=len(test_docs),
            tokenizer_sha256=file_sha256(), train_files=[os.path.basename(x) for x in train_files],
            held_out_file=os.path.basename(held_out_file))
with open(f"{args.out}/meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print(json.dumps(meta, indent=2))
