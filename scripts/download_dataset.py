import argparse
from huggingface_hub import hf_hub_download

REPO = "HuggingFaceFW/fineweb-edu"
VAL_SHARD = 13
name = lambda i: f"sample/10BT/{i:03d}_00000.parquet"

parser = argparse.ArgumentParser()
parser.add_argument("-n", type=int, default=1, help="number of training shards (0..12) to download")
args = parser.parse_args()

for i in list(range(args.n)) + [VAL_SHARD]:
    print(hf_hub_download(REPO, name(i), repo_type="dataset", local_dir="data/fineweb-edu"))
