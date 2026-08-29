"""Image-features-to-caption model: ResNet features seed an LSTM decoder."""

import torch
import torch.nn as nn


class CaptionModel(nn.Module):
    def __init__(self, feature_size: int, embedding_size: int, hidden_size: int, vocab_size: int):
        super().__init__()

        # Convert words to vectors
        self.embedding = nn.Embedding(vocab_size, embedding_size)

        # Convert ResNet features to LSTM hidden state
        self.feature_to_hidden = nn.Linear(feature_size, hidden_size)

        # LSTM decoder
        self.lstm = nn.LSTM(embedding_size, hidden_size, batch_first=True)

        # Convert LSTM output to vocabulary scores
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, features: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        # ResNet features to initial hidden state
        hidden = self.feature_to_hidden(features).unsqueeze(0)

        # Initial cell state
        cell = torch.zeros_like(hidden)

        # Caption words to embeddings
        embeddings = self.embedding(captions)

        # LSTM
        output, _ = self.lstm(embeddings, (hidden, cell))

        # Predict next word
        return self.fc(output)
