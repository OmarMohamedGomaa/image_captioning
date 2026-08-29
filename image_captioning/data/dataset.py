"""Flickr8k dataset and dataloader construction."""

import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from .vocabulary import Vocabulary

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_inverse_normalize() -> transforms.Normalize:
    """Undo ImageNet normalization, e.g. for displaying tensors as images."""
    return transforms.Normalize(
        mean=[-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)],
        std=[1 / s for s in IMAGENET_STD],
    )


class FlickrDataset(Dataset):
    """One sample per (image, caption) pair - Flickr8k has 5 captions per image."""

    def __init__(self, image_dir, captions_file, vocab: Vocabulary, max_len=30, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.vocab = vocab
        self.max_len = max_len

        df = pd.read_csv(captions_file)  # columns: image, caption
        # Keep only images that actually exist on disk
        existing = set(os.listdir(image_dir))
        df = df[df["image"].isin(existing)]
        self.samples = list(zip(df["image"], df["caption"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_name, caption = self.samples[idx]
        image_path = os.path.join(self.image_dir, image_name)
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        ids, length = self.vocab.encode(str(caption), self.max_len, add_special=True)
        caption_tensor = torch.tensor(ids, dtype=torch.long)
        return image, caption_tensor, length


def build_vocab(captions_file: str, max_size: int = 10_000) -> Vocabulary:
    captions_df = pd.read_csv(captions_file)
    vocab = Vocabulary(max_size=max_size).build(captions_df["caption"].astype(str).tolist())
    print(f"Vocabulary size: {len(vocab)}")
    return vocab


def build_dataset(image_dir: str, captions_file: str, vocab: Vocabulary, max_len: int) -> FlickrDataset:
    return FlickrDataset(
        image_dir=image_dir,
        captions_file=captions_file,
        vocab=vocab,
        max_len=max_len,
        transform=build_transform(),
    )


def split_dataset(dataset: FlickrDataset, train_frac: float, val_frac: float):
    train_size = int(train_frac * len(dataset))
    val_size = int(val_frac * len(dataset))
    test_size = len(dataset) - train_size - val_size
    return random_split(dataset, [train_size, val_size, test_size])


def build_dataloaders(dataset: FlickrDataset, train_frac: float, val_frac: float, batch_size: int):
    train_ds, val_ds, test_ds = split_dataset(dataset, train_frac, val_frac)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return (train_loader, val_loader, test_loader), (train_ds, val_ds, test_ds)
