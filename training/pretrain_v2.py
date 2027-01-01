"""R5: pretrains NOVA v2 from random weights. Resumable, saves often.
  python training/pretrain_v2.py --hours 8            first night
  python training/pretrain_v2.py --hours 8 --resume   next nights
Ctrl+C stops and saves. Old models are not touched."""
import argparse
import ctypes
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from model.nova2 import Nova2
from tokenizer.bpe_tokenizer import BPETokenizer
from training.trainer import learning_rate, make_optimizer
from utils.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from utils.config import PROCESSED, ROOT, load_settings, utf8_console
from utils.device import free_ram_gb, setup_device
from utils.logger import get_logger, log_loss


def batch(data, size, context, generator=None):
    starts = torch.randint(len(data) - context - 1, (size,), generator=generator).tolist()
    rows = torch.from_numpy(np.stack([data[s:s + context + 1] for s in starts]).astype(np.int64))
    return rows[:, :-1], rows[:, 1:]


def stay_awake():
    if os.name == "nt":   # ask Windows not to sleep while training (the screen may still turn off)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


@torch.no_grad()
def validate(model, data, cfg, context):
    model.eval()
    generator = torch.Generator().manual_seed(123)
    losses = [model(*batch(data, cfg["batch_size"], context, generator))[1].item() for _ in range(cfg["eval_batches"])]
    model.train()
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--config", default="model_v2_laptop.json")
    args = parser.parse_args()

    utf8_console()
    settings = load_settings()
    config = json.loads((ROOT / "config" / args.config).read_text())
    cfg, context = dict(config["train"]), config["model"]["context_length"]
    setup_device(settings["system"]["threads"])
    torch.manual_seed(settings["data"]["seed"])
    log = get_logger("pretrain_v2")

    latest = latest_checkpoint("v2")
    if latest and not args.resume:
        sys.exit("A v2 model exists. Add --resume, or rename checkpoints\\v2 to start again.")
    if args.resume and not latest:
        sys.exit("Nothing to resume.")
    train_file, val_file = PROCESSED / "v2_train.bin", PROCESSED / "v2_val.bin"
    if not train_file.exists():
        sys.exit("Run python tools/prepare_v2.py first.")
    train = np.memmap(train_file, dtype=np.uint16, mode="r")
    val = np.memmap(val_file, dtype=np.uint16, mode="r")
    tok = BPETokenizer.load(ROOT / "tokenizer" / "bpe_4000.json")
    if tok.vocab_size > config["model"]["vocab_size"]:
        sys.exit("The tokenizer is bigger than the model vocabulary.")

    state = load_checkpoint(latest) if latest else None
    if state and state["model_config"] != config["model"]:
        sys.exit("This checkpoint was made with a different model config.")
    model = Nova2(**config["model"])
    optimizer = make_optimizer(model, cfg)
    step, trained_seconds = 0, 0.0
    cfg["max_steps"] = int(cfg["epochs"] * len(train) / (cfg["batch_size"] * context))
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, trained_seconds, cfg["max_steps"] = state["step"], state["train_seconds"], state["max_steps"]

    log.info(f"Parameters {model.count_parameters():,} | step {step}/{cfg['max_steps']} | free RAM {free_ram_gb():.1f} GB")
    if free_ram_gb() < 1.2:
        log.info("WARNING: low free RAM. Close browsers and other apps, or training will crawl.")
    stay_awake()
    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    started, mark, running, seen, history = time.time(), time.time(), 0.0, 0, []
    val_loss = state["val_loss"] if state else float("inf")

    def save():
        save_checkpoint("v2", {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "model_config": config["model"], "val_loss": val_loss, "max_steps": cfg["max_steps"],
                               "train_seconds": trained_seconds + time.time() - started},
                        cfg["keep"], settings["system"]["min_free_disk_gb"], log)

    model.train()
    saved_step = step
    while step < cfg["max_steps"] and not stop["now"] and time.time() - started < args.hours * 3600:
        step += 1
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, cfg)
        loss = model(*batch(train, cfg["batch_size"], context))[1]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        running, seen = running + loss.item(), seen + 1
        if step % cfg["log_interval"] == 0:
            rate = seen * cfg["batch_size"] * context / max(1e-9, time.time() - mark)
            log.info(f"step {step}/{cfg['max_steps']} | loss {running / seen:.3f} | ~{rate:,.0f} tok/s")
        if step % cfg["eval_interval"] == 0:
            val_loss = validate(model, val, cfg, context)
            history.append(val_loss)
            log.info(f"VALIDATION {val_loss:.3f} | perplexity {math.exp(min(val_loss, 20)):.1f}")
            log_loss("v2", step, running / max(1, seen), val_loss, optimizer.param_groups[0]["lr"])
            save()   # save before anything else can go wrong
            torch.manual_seed(step)
            sample = model.generate(tok.encode("The sun is"), 40, eos_id=tok.special["<eos>"])
            log.info("SAMPLE: The sun is" + tok.decode(sample))
            model.train()
            if len(history) > 3 and history[-1] > history[-2] > history[-3] > history[-4]:
                log.info("WARNING: validation loss rose 3 times in a row (possible overfitting).")
            mark, running, seen = time.time(), 0.0, 0

    if step != saved_step and (not history or step % cfg["eval_interval"]):
        val_loss = validate(model, val, cfg, context)
        save()
    log.info(f"Stopped at step {step}/{cfg['max_steps']}. Session: {(time.time() - started) / 3600:.1f} h")


if __name__ == "__main__":
    main()
