"""NOVA v2: bigger GPT-style Transformer with padding masks, a KV cache and repetition control.
Weights start random. The old model in transformer.py stays untouched."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, past=None, keep=None):
        batch, length, dim = x.shape
        q, k, v = (t.view(batch, length, self.heads, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        if past is not None:                       # KV cache: old tokens are not recomputed
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        total = k.size(2)
        mask = None
        if past is not None or keep is not None:
            columns = torch.arange(total, device=x.device)[None, :]
            rows = (torch.arange(length, device=x.device) + total - length)[:, None]
            mask = (columns <= rows)[None, None]
            if keep is not None:                   # hide padding; a token may always see itself
                mask = mask & (keep[:, None, None, :] | (columns == rows)[None, None])
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(batch, length, dim)), (k, v)


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = Attention(dim, heads, dropout)
        self.net = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Dropout(dropout))

    def forward(self, x, past=None, keep=None):
        out, present = self.attention(self.norm1(x), past, keep)
        x = x + out
        return x + self.net(self.norm2(x)), present


class Nova2(nn.Module):
    def __init__(self, vocab_size, n_layers, n_heads, embed_dim, context_length, dropout):
        super().__init__()
        self.context_length = context_length
        self.token = nn.Embedding(vocab_size, embed_dim)
        self.position = nn.Embedding(context_length, embed_dim)
        self.blocks = nn.ModuleList(Block(embed_dim, n_heads, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                scale = 0.02 / (2 * n_layers) ** 0.5 if name.endswith(("proj", "net.2")) else 0.02
                nn.init.normal_(module.weight, 0.0, scale)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        self.head.weight = self.token.weight

    def forward(self, ids, targets=None, pad_id=None, past=None):
        seen = past[0][0].size(2) if past else 0
        x = self.token(ids) + self.position(torch.arange(seen, seen + ids.size(1), device=ids.device))
        keep = None if pad_id is None else ids != pad_id
        present = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, past[i] if past else None, keep)
            present.append(cache)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
        return logits, loss, present

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=200, temperature=0.8, top_k=50, top_p=0.92,
                 repetition_penalty=1.15, eos_id=None, window=64):
        self.eval()
        ids, new, past = list(prompt), [], None
        keep = self.context_length * 3 // 4
        for _ in range(max_new_tokens):
            if past is None or past[0][0].size(2) >= self.context_length:   # start or context full
                logits, _, past = self(torch.tensor([ids[-keep:]]))
            else:
                logits, _, past = self(torch.tensor([ids[-1:]]), past=past)
            logits = logits[0, -1].clone()
            for token in set(new[-window:]):       # only its own recent words, so it may repeat yours
                logits[token] = logits[token] / repetition_penalty if logits[token] > 0 \
                    else logits[token] * repetition_penalty
            if temperature <= 0:
                token = int(logits.argmax())
            else:
                logits /= temperature
                if top_k > 0:
                    logits[logits < torch.topk(logits, min(top_k, len(logits))).values[-1]] = float("-inf")
                probs = logits.softmax(-1)
                if 0 < top_p < 1:
                    ordered, index = probs.sort(descending=True)
                    ordered[ordered.cumsum(0) - ordered > top_p] = 0
                    probs = torch.zeros_like(probs).scatter_(0, index, ordered)
                token = int(torch.multinomial(probs, 1))
            if token == eos_id:
                break
            ids.append(token)
            new.append(token)
        return new
