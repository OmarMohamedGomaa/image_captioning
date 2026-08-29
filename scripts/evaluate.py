"""Evaluate a trained checkpoint: test loss, BLEU score, and sample predictions.

Usage:
    python scripts/evaluate.py --checkpoint caption_model.pth --max-images 200
"""

import argparse
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch.nn as nn

# Allow running this script directly without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from image_captioning.checkpoint import load_checkpoint
from image_captioning.config import cfg, get_device, set_seed
from image_captioning.data.dataset import build_dataloaders, build_dataset, build_inverse_normalize
from image_captioning.engine.inference import generate_caption
from image_captioning.engine.trainer import evaluate as evaluate_loss
from image_captioning.evaluation.bleu import build_references, evaluate_bleu
from image_captioning.models.feature_extractor import build_feature_extractor


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", default=cfg.image_dir)
    parser.add_argument("--captions-file", default=cfg.captions_file)
    parser.add_argument("--checkpoint", default=cfg.checkpoint_path)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--max-images", type=int, default=200,
                         help="Cap on images scored for BLEU; use -1 for the full test set")
    parser.add_argument("--num-samples", type=int, default=6,
                         help="Number of sample predictions to plot")
    parser.add_argument("--no-plot", action="store_true", help="Skip the sample prediction plot")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(cfg.seed)
    device = get_device()

    caption_model, vocab, max_len = load_checkpoint(args.checkpoint, device)
    feature_extractor = build_feature_extractor(device)

    # NOTE: rebuilding the dataset/splits with the same seed and call order
    # as scripts/train.py reproduces the same train/val/test split.
    dataset = build_dataset(args.image_dir, args.captions_file, vocab, max_len)
    (_train_loader, _val_loader, test_loader), (_train_ds, _val_ds, test_ds) = build_dataloaders(
        dataset, cfg.train_frac, cfg.val_frac, args.batch_size
    )

    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    test_loss = evaluate_loss(caption_model, feature_extractor, test_loader, criterion, device, len(vocab))
    print(f"Test loss: {test_loss:.4f}")

    max_images = None if args.max_images == -1 else args.max_images
    references_by_image = build_references(dataset, test_ds.indices)
    evaluate_bleu(
        caption_model, feature_extractor, vocab, dataset, references_by_image,
        device, max_len, max_images=max_images, seed=cfg.seed,
    )

    if not args.no_plot:
        show_predictions(caption_model, feature_extractor, vocab, dataset, test_ds, device, max_len, args.num_samples)


def show_predictions(caption_model, feature_extractor, vocab, dataset, test_ds, device, max_len, n):
    inv_normalize = build_inverse_normalize()
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    indices = random.sample(range(len(test_ds)), min(n, len(test_ds)))
    for ax, idx in zip(axes, indices):
        image_tensor, true_caption_ids, _ = test_ds[idx]
        predicted = generate_caption(caption_model, feature_extractor, vocab, image_tensor, device, max_len)
        true_caption = vocab.decode(true_caption_ids.tolist(), skip_special=True)

        img_display = inv_normalize(image_tensor).permute(1, 2, 0).clamp(0, 1).numpy()
        ax.imshow(img_display)
        ax.set_title(f"Pred: {predicted}\nTrue: {true_caption}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("sample_predictions.png")
    print("Sample predictions saved to sample_predictions.png")


if __name__ == "__main__":
    main()
