"""Times the new model on your CPU. Random data, nothing saved.  Usage: python tools/bench_v2.py [model_v2_laptop.json]"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from model.nova2 import Nova2
from utils.config import ROOT, load_settings
from utils.device import free_ram_gb, memory_mb, setup_device


def main():
    setup_device(load_settings()["system"]["threads"])
    config = json.loads((ROOT / "config" / (sys.argv[1] if len(sys.argv) > 1 else "model_v2.json")).read_text())
    model = Nova2(**config["model"])
    batch, context = config["bench"]["batch_size"], config["model"]["context_length"]
    print(f"Parameters: {model.count_parameters():,} | free RAM: {free_ram_gb():.1f} GB")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    ids = torch.randint(5, config["model"]["vocab_size"], (batch, context))
    times = []
    for _ in range(config["bench"]["steps"]):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        model(ids, ids.roll(-1, 1))[1].backward()
        optimizer.step()
        times.append(time.perf_counter() - start)
    step = sorted(times[2:])[len(times[2:]) // 2]
    speed = batch * context / step
    corpus = ROOT / "data" / "corpus" / "simplewiki.txt"
    tokens = (corpus.stat().st_size if corpus.exists() else 100 * 1024 ** 2) / 3.61
    print(f"{step:.2f} s per step | {speed:,.0f} tokens per second | RAM used {memory_mb():.0f} MB")
    print(f"One pass over your corpus ({tokens / 1e6:.0f}M tokens): about {tokens / speed / 3600:.1f} hours")
    start = time.perf_counter()
    model.generate([5, 6, 7], 60)
    print(f"Writing speed: {60 / (time.perf_counter() - start):.0f} tokens per second")


if __name__ == "__main__":
    main()
