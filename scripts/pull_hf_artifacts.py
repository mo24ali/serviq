"""Download public Serviq model artifacts from the owner's HF namespace."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

REPOS = {
    "lora": ("Moussa-Mohammed/qwen2.5-1.5b-customer-support-lora", "artifacts/adapters/lora"),
    "qlora": ("Moussa-Mohammed/qwen2.5-1.5b-customer-support-qlora-adapter", "artifacts/adapters/qlora"),
    "gguf": ("Moussa-Mohammed/qwen2.5-1.5b-customer-support-lora-gguf", "artifacts/models/gguf"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", nargs="+", choices=REPOS, default=list(REPOS))
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    for item in args.artifacts:
        repo, directory = REPOS[item]
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {repo} -> {destination}")
        snapshot_download(repo_id=repo, revision=args.revision, local_dir=str(destination))


if __name__ == "__main__":
    main()
