"""NOVA: a small GPT-style Transformer with random initial weights."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.embeddings import Embeddings
from model.layers import TransformerBlock


class NovaModel(nn.Module):
    def __init__(self, vocab_size, n_layers, n_heads, embed_dim, context_length, dropout):
        super().__init__()
        self.context_length = context_length
        self.embeddings = Embeddings(vocab_size, context_length, embed_dim, dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(embed_dim, n_heads, context_length, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.apply(self._init_weights)
        self.head.weight = self.embeddings.token.weight   # weight tying

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, ids, targets=None):
        x = self.embeddings(ids)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:   # next-token prediction; -100 positions are ignored
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
        return logits, loss

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens, temperature=0.8, top_k=40, top_p=0.9, stop=None):
        self.eval()
        ids = list(prompt_ids) or [10]
        new = []
        for _ in range(max_new_tokens):
            window = torch.tensor([ids[-self.context_length:]], dtype=torch.long)
            logits = self(window)[0][0, -1]
            if temperature <= 0:
                token = int(logits.argmax())
            else:
                logits = logits / temperature
                if top_k > 0:
                    cutoff = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                    logits[logits < cutoff] = float("-inf")
                probs = logits.softmax(dim=-1)
                if 0 < top_p < 1:
                    ordered, index = probs.sort(descending=True)
                    ordered[ordered.cumsum(0) - ordered > top_p] = 0.0
                    probs = torch.zeros_like(probs).scatter_(0, index, ordered)
                token = int(torch.multinomial(probs, 1))
            ids.append(token)
            new.append(token)
            if stop and new[-len(stop):] == stop:
                return new[:-len(stop)]
        return new
