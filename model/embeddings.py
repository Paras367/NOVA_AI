"""Token + position embeddings."""
import torch
import torch.nn as nn


class Embeddings(nn.Module):
    def __init__(self, vocab_size, context_length, embed_dim, dropout):
        super().__init__()
        self.token = nn.Embedding(vocab_size, embed_dim)
        self.position = nn.Embedding(context_length, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        return self.dropout(self.token(ids) + self.position(positions))
