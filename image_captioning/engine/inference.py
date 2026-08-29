"""Greedy decoding: turn one image tensor into a generated caption string."""

import torch

from ..models.feature_extractor import extract_features


@torch.no_grad()
def generate_caption(caption_model, feature_extractor, vocab, image_tensor: torch.Tensor,
                      device: torch.device, max_len: int) -> str:
    """image_tensor should be a single already-transformed image, shape (C, H, W)."""
    caption_model.eval()
    image_tensor = image_tensor.unsqueeze(0)  # (1, C, H, W)
    features = extract_features(feature_extractor, image_tensor, device)  # (1, feature_size)

    hidden = caption_model.feature_to_hidden(features).unsqueeze(0)  # (1, 1, H)
    cell = torch.zeros_like(hidden)

    token = torch.tensor([[vocab.sos_idx]], device=device)  # (1, 1)
    generated_ids = []

    for _ in range(max_len):
        embedded = caption_model.embedding(token)  # (1, 1, E)
        output, (hidden, cell) = caption_model.lstm(embedded, (hidden, cell))
        logits = caption_model.fc(output.squeeze(1))  # (1, V)
        next_id = logits.argmax(dim=-1).item()

        if next_id == vocab.eos_idx:
            break
        generated_ids.append(next_id)
        token = torch.tensor([[next_id]], device=device)

    return vocab.decode(generated_ids, skip_special=True)
