from huggingface_hub import hf_hub_download

REPO = "karpathy/nanochat-d34"

for name in ["tokenizer.pkl", "token_bytes.pt"]:
    print(hf_hub_download(REPO, name, local_dir="tokenizer"))