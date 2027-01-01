"""Checkpoints: saved safely, never overwritten."""
import os
import re
import torch
from utils.config import CHECKPOINTS
from utils.device import require_disk

PATTERN = re.compile(r"step_(\d+)(?:_v(\d+))?\.pt$")


def list_checkpoints(stage):
    folder = CHECKPOINTS / stage
    found = []
    for path in folder.glob("step_*.pt"):
        match = PATTERN.search(path.name)
        if match:
            found.append((int(match.group(1)), int(match.group(2) or 1), path))
    return [item[2] for item in sorted(found)]


def latest_checkpoint(stage):
    items = list_checkpoints(stage)
    return items[-1] if items else None


def load_checkpoint(path):
    # weights_only=True: loads tensors and plain data, never runs code from the file
    return torch.load(path, map_location="cpu", weights_only=True)


def save_checkpoint(stage, state, keep, min_free_gb, log):
    require_disk(min_free_gb)
    folder = CHECKPOINTS / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"step_{state['step']:06d}.pt"
    version = 2
    while path.exists():
        path = folder / f"step_{state['step']:06d}_v{version}.pt"
        version += 1
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)   # half-written files never become checkpoints
    log.info(f"Saved {stage}/{path.name}")
    prune(stage, keep, log)
    return path


def prune(stage, keep, log):
    """Keep the newest `keep` files plus the best validation one. Every removal is logged."""
    items = list_checkpoints(stage)
    if keep <= 0 or len(items) <= keep:
        return
    best = min(items, key=lambda p: load_checkpoint(p)["val_loss"])
    for path in items[:-keep]:
        if path != best:
            path.unlink()
            log.info(f"Removed old checkpoint {path.name} (keep_checkpoints={keep})")
