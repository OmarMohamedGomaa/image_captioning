"""Download a checkpoint from the Hugging Face Hub for local inference or serving.

Usage:
    python scripts/download_from_hub.py --repo-id your-username/flickr8k-image-captioning
"""

import argparse

from huggingface_hub import hf_hub_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--filename", default="caption_model.pth")
    parser.add_argument("--local-dir", default=".")
    args = parser.parse_args()

    path = hf_hub_download(repo_id=args.repo_id, filename=args.filename, local_dir=args.local_dir)
    print(f"Downloaded to {path}")


if __name__ == "__main__":
    main()
