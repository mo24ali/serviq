"""Upload an adapter/model folder to a Hugging Face repository."""
import argparse
import os
from pathlib import Path
from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("repo_id", help="Your namespace/repository")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--commit-message", default="Upload Serviq model artifact")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"Folder does not exist: {args.folder}")
    if not os.getenv("HF_TOKEN"):
        parser.error("Set HF_TOKEN in the environment (never pass it as a CLI argument).")
    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(args.folder), repo_id=args.repo_id, repo_type="model",
                      commit_message=args.commit_message,
                      ignore_patterns=["*.pt", "optimizer*", "scheduler*", "rng_state*"])
    print(f"Uploaded {args.folder} to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
