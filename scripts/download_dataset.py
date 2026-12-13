from huggingface_hub import hf_hub_download

for name in ["TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt"]:
    print(hf_hub_download("roneneldan/TinyStories", name, repo_type="dataset", local_dir="data"))