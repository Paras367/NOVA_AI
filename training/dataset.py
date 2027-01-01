"""Memory-mapped datasets: data stays on disk, only batches enter RAM."""
import json
import numpy as np
import torch
from utils.config import PROCESSED

PAD = 512           # padding marker inside chat .bin files
LOSS_FLAG = 256     # added to a byte when the model must learn to predict it


class PretrainData:
    def __init__(self, path, context_length):
        if not path.exists() or path.stat().st_size <= context_length + 1:
            raise RuntimeError(f"{path.name} is missing or too small. Add data and run prepare_data.py")
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        self.context = context_length

    def batch(self, batch_size, generator=None):
        starts = torch.randint(len(self.data) - self.context, (batch_size,), generator=generator).tolist()
        chunks = np.stack([self.data[s:s + self.context + 1] for s in starts]).astype(np.int64)
        chunks = torch.from_numpy(chunks)
        return chunks[:, :-1], chunks[:, 1:]


class ChatData:
    """Fixed-width rows of (context_length + 1) uint16 values."""

    def __init__(self, path, context_length):
        meta_path = PROCESSED / "chat_meta.json"
        if not path.exists() or path.stat().st_size == 0 or not meta_path.exists():
            raise RuntimeError(f"{path.name} is missing or empty. Run prepare_data.py")
        if json.loads(meta_path.read_text())["context_length"] != context_length:
            raise RuntimeError("context_length changed. Run prepare_data.py again")
        self.rows = np.memmap(path, dtype=np.uint16, mode="r").reshape(-1, context_length + 1)

    def batch(self, batch_size, generator=None):
        picks = torch.randint(len(self.rows), (batch_size,), generator=generator).numpy()
        rows = torch.from_numpy(self.rows[picks].astype(np.int64))
        # Right padding + causal attention means real tokens never see the padding
        x = rows[:, :-1] & 255
        next_values = rows[:, 1:]
        learn = (next_values != PAD) & ((next_values & LOSS_FLAG) != 0)
        y = torch.where(learn, next_values & 255, torch.full_like(next_values, -100))
        return x, y
