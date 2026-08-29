"""Train the image captioning model end to end.

Usage:
    python scripts/train.py --epochs 5 --batch-size 32 --lr 1e-3
"""

import argparse
import sys
from pathlib import Path

# Allow running this script directly without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from image_captioning.checkpoint import save_checkpoint
from image_captioning.config import cfg, get_device, set_seed
from image_captioning.data.dataset import build_dataloaders, build_dataset, build_vocab
from image_captioning.engine.trainer import fit
from image_captioning.models.caption_model import CaptionModel
from image_captioning.models.feature_extractor import build_feature_extractor


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", default=cfg.image_dir)
    parser.add_argument("--captions-file", default=cfg.captions_file)
    parser.add_argument("--epochs", type=int, default=cfg.num_epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.learning_rate)
    parser.add_argument("--checkpoint", default=cfg.checkpoint_path)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(cfg.seed)
    device = get_device()

    vocab = build_vocab(args.captions_file, max_size=cfg.vocab_max_size)
    dataset = build_dataset(args.image_dir, args.captions_file, vocab, cfg.max_len)
    (train_loader, val_loader, _test_loader), _splits = build_dataloaders(
        dataset, cfg.train_frac, cfg.val_frac, args.batch_size
    )

    feature_extractor = build_feature_extractor(device)
    caption_model = CaptionModel(
        feature_size=cfg.feature_size,
        embedding_size=cfg.embedding_size,
        hidden_size=cfg.hidden_size,
        vocab_size=len(vocab),
    ).to(device)

    caption_model = fit(
        caption_model, feature_extractor, train_loader, val_loader, vocab, device,
        num_epochs=args.epochs, learning_rate=args.lr,
    )

    save_checkpoint(
        args.checkpoint, caption_model, vocab,
        feature_size=cfg.feature_size, embedding_size=cfg.embedding_size,
        hidden_size=cfg.hidden_size, max_len=cfg.max_len,
    )


if __name__ == "__main__":
    main()
