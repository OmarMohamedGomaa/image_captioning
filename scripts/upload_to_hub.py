"""Upload the trained checkpoint to the Hugging Face Hub for public sharing.

One-time setup:
    pip install huggingface_hub
    huggingface-cli login          # paste an access token from huggingface.co/settings/tokens

Usage:
    python scripts/upload_to_hub.py --repo-id your-username/flickr8k-image-captioning
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="e.g. your-username/flickr8k-image-captioning")
    parser.add_argument("--checkpoint", default="caption_model.pth")
    parser.add_argument("--model-card", default=None, help="Optional markdown file to upload as the repo's README")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    create_repo(args.repo_id, private=args.private, exist_ok=True)

    api = HfApi()
    api.upload_file(
        path_or_fileobj=args.checkpoint,
        path_in_repo=Path(args.checkpoint).name,
        repo_id=args.repo_id,
    )
    if args.model_card:
        api.upload_file(
            path_or_fileobj=args.model_card,
            path_in_repo="README.md",
            repo_id=args.repo_id,
        )

    print(f"Uploaded. View it at: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
