"""Download and unzip the Flickr8k dataset from Kaggle.

Requires a kaggle.json API token in ~/.kaggle/kaggle.json (or /root/.kaggle/
in Colab). Get one at kaggle.com -> Settings -> API -> Create New Token.

Usage:
    python scripts/download_data.py
"""

import os
import subprocess
import zipfile


def main():
    kaggle_dir = os.path.expanduser("~/.kaggle")
    token_path = os.path.join(kaggle_dir, "kaggle.json")
    if not os.path.exists(token_path):
        raise FileNotFoundError(
            f"No Kaggle token found at {token_path}. Download one from "
            "kaggle.com -> Settings -> API -> Create New Token, then place it there "
            "(chmod 600)."
        )

    subprocess.run(
        ["kaggle", "datasets", "download", "-d", "adityajn105/flickr8k"],
        check=True,
    )

    with zipfile.ZipFile("flickr8k.zip") as zf:
        zf.extractall("flickr8k")

    print("Dataset ready at ./flickr8k")


if __name__ == "__main__":
    main()
