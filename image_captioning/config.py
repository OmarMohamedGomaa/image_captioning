"""Central place for hyperparameters, paths, and reproducibility settings.

Import this module and read `cfg` rather than hardcoding these values
elsewhere, so there is exactly one place to change them.
"""

import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Config:
    # Data
    image_dir: str = "flickr8k/Images"
    captions_file: str = "flickr8k/captions.txt"
    max_len: int = 30
    vocab_max_size: int = 10_000
    train_frac: float = 0.8
    val_frac: float = 0.1  # test_frac is whatever remains

    # Model
    feature_size: int = 2048  # ResNet-50 output size (fc replaced with Identity)
    embedding_size: int = 256
    hidden_size: int = 512

    # Training
    batch_size: int = 32
    num_epochs: int = 5
    learning_rate: float = 1e-3

    # Misc
    seed: int = 42
    checkpoint_path: str = "caption_model.pth"


cfg = Config()


def set_seed(seed: int = cfg.seed) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    return device
