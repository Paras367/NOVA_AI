"""Phase 6: model initialization and parameter count.  Usage: python test_phase6.py
Naya dimaag, bilkul khaali (a brand-new brain, completely blank). Nothing is saved."""
import math
import sys
import time

import torch

from model.transformer import NovaModel
from utils.config import load_settings, utf8_console
from utils.device import memory_mb, setup_device

failures = []


def check(label, ok, detail=""):
    print(f"  {'OK  ' if ok else 'FAIL'}  {label} {detail}")
    if not ok:
        failures.append(label)


def count(module):
    return sum(p.numel() for p in module.parameters())


def main():
    utf8_console()
    settings = load_settings()
    setup_device(settings["system"]["threads"])
    cfg, train = settings["model"], settings["pretrain"]
    context = cfg["context_length"]
    torch.manual_seed(settings["data"]["seed"])
    model = NovaModel(**cfg)

    print("\n[1] Parameters")
    print(f"  token embeddings    : {count(model.embeddings.token):>8,}  (shared with output layer)")
    print(f"  position embeddings : {count(model.embeddings.position):>8,}")
    for number, block in enumerate(model.blocks, 1):
        print(f"  transformer block {number} : {count(block):>8,}")
    print(f"  final layer norm    : {count(model.norm):>8,}")
    total = model.count_parameters()
    print(f"  TOTAL               : {total:>8,}  (~{total * 4 / 1024 ** 2:.1f} MB of weights)")
    d, c = cfg["embed_dim"], context
    per_block = 12 * d * d + 13 * d   # attention + feed-forward + 2 layer norms
    check("count matches the hand formula", total == 256 * d + c * d + cfg["n_layers"] * per_block + 2 * d)

    print("\n[2] Forward pass")
    ids = torch.randint(256, (4, context))
    model.eval()
    with torch.no_grad():
        logits, loss = model(ids, torch.randint(256, (4, context)))
        check("output shape", logits.shape == (4, context, 256), str(tuple(logits.shape)))
        check("untrained loss is near ln(256)", abs(loss.item() - math.log(256)) < 0.3,
              f"({loss.item():.3f} vs {math.log(256):.3f})")

        changed = ids.clone()
        half = context // 2
        changed[:, half:] = (changed[:, half:] + 1) % 256
        other = model(changed)[0]
        check("cannot see future tokens", torch.allclose(logits[:, :half], other[:, :half], atol=1e-5))

        torch.manual_seed(999)
        twin = NovaModel(**cfg)
        check("weights are random, not loaded",
              not torch.equal(twin.embeddings.token.weight, model.embeddings.token.weight))

    print("\n[3] Speed on your CPU (random data, throwaway run)")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = torch.randint(256, (train["batch_size"], context))
    times = []
    for _ in range(12):
        start = time.perf_counter()
        optimizer.zero_grad()
        model(batch, batch.roll(-1, 1))[1].backward()
        optimizer.step()
        times.append(time.perf_counter() - start)
    per_step = sorted(times[2:])[len(times[2:]) // 2]   # median, after warm-up
    print(f"  {per_step * 1000:.0f} ms per step -> {train['max_steps']} steps take about "
          f"{per_step * train['max_steps'] / 60:.1f} min")
    print(f"  Process memory: {memory_mb():.0f} MB")

    if failures:
        print(f"\n{len(failures)} test(s) failed. Paste this whole output back.")
        sys.exit(1)
    print("\nZabardast! The model is built and ready to learn.")


if __name__ == "__main__":
    main()