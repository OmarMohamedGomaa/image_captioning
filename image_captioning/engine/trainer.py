"""Training and evaluation loops for CaptionModel."""

import torch
import torch.nn as nn

from ..models.feature_extractor import extract_features


def train_one_epoch(caption_model, feature_extractor, loader, criterion, optimizer, device, vocab_size):
    caption_model.train()
    total_loss = 0.0
    for images, captions, _lengths in loader:
        images = images.to(device)
        captions = captions.to(device)

        features = extract_features(feature_extractor, images, device)

        inputs = captions[:, :-1]  # teacher forcing: feed all but last token
        targets = captions[:, 1:]  # predict the next token

        outputs = caption_model(features, inputs)  # (B, T-1, V)
        loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(caption_model, feature_extractor, loader, criterion, device, vocab_size):
    caption_model.eval()
    total_loss = 0.0
    for images, captions, _lengths in loader:
        images = images.to(device)
        captions = captions.to(device)
        features = extract_features(feature_extractor, images, device)
        inputs = captions[:, :-1]
        targets = captions[:, 1:]
        outputs = caption_model(features, inputs)
        loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))
        total_loss += loss.item()
    return total_loss / len(loader)


def fit(caption_model, feature_extractor, train_loader, val_loader, vocab, device,
        num_epochs: int, learning_rate: float):
    """Run the full training loop and return the trained model."""
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    optimizer = torch.optim.Adam(caption_model.parameters(), lr=learning_rate)
    vocab_size = len(vocab)

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(
            caption_model, feature_extractor, train_loader, criterion, optimizer, device, vocab_size
        )
        val_loss = evaluate(
            caption_model, feature_extractor, val_loader, criterion, device, vocab_size
        )
        print(f"Epoch {epoch + 1}/{num_epochs} - train loss: {train_loss:.4f} - val loss: {val_loss:.4f}")

    return caption_model
