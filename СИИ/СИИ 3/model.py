"""Символьная autoregressive LSTM для генерации текста."""
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelConfig:
    vocab_size: int
    embedding_dim: int = 64
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2


class CharLSTM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.lstm = nn.LSTM(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(self, token_ids: torch.Tensor, hidden=None):
        embedded = self.embedding(token_ids)
        features, hidden = self.lstm(embedded, hidden)
        logits = self.output(features)
        return logits, hidden
