"""Save/load a trained CaptionModel along with its vocabulary and hyperparameters."""

import torch

from .data.vocabulary import Vocabulary
from .models.caption_model import CaptionModel


def save_checkpoint(path: str, caption_model: CaptionModel, vocab: Vocabulary,
                     feature_size: int, embedding_size: int, hidden_size: int, max_len: int) -> None:
    torch.save({
        "model_state_dict": caption_model.state_dict(),
        "vocab_word2idx": vocab.word2idx,
        "vocab_idx2word": vocab.idx2word,
        "feature_size": feature_size,
        "embedding_size": embedding_size,
        "hidden_size": hidden_size,
        "vocab_size": len(vocab),
        "max_len": max_len,
    }, path)
    print(f"Model saved to {path}")


def load_checkpoint(path: str, device: torch.device):
    """Returns (caption_model, vocab, max_len) rebuilt from a saved checkpoint."""
    checkpoint = torch.load(path, map_location=device)

    vocab = Vocabulary()
    vocab.word2idx = checkpoint["vocab_word2idx"]
    vocab.idx2word = checkpoint["vocab_idx2word"]

    caption_model = CaptionModel(
        feature_size=checkpoint["feature_size"],
        embedding_size=checkpoint["embedding_size"],
        hidden_size=checkpoint["hidden_size"],
        vocab_size=checkpoint["vocab_size"],
    ).to(device)
    caption_model.load_state_dict(checkpoint["model_state_dict"])
    caption_model.eval()

    return caption_model, vocab, checkpoint["max_len"]
