"""R6: teaches the pretrained v2 model to answer.  Usage: python training/finetune_v2.py [--resume]
Starts from your best pretraining checkpoint, which stays untouched."""
import argparse
import json
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from model.nova2 import Nova2
from tokenizer.bpe_tokenizer import BPETokenizer
from training.pretrain_v2 import stay_awake
from training.trainer import learning_rate, make_optimizer
from utils.checkpoint import latest_checkpoint, list_checkpoints, load_checkpoint, save_checkpoint
from utils.config import PROCESSED, ROOT, load_settings, utf8_console
from utils.device import setup_device
from utils.logger import get_logger, log_loss


def batch(rows, size, generator=None):
    picks = torch.randint(len(rows), (size,), generator=generator).numpy()
    data = torch.from_numpy(rows[picks].astype(np.int64))
    ids, learn = data[:, 0], data[:, 1]
    targets = torch.where(learn[:, 1:] == 1, ids[:, 1:], -100)
    return ids[:, :-1], targets


@torch.no_grad()
def validate(model, rows, size):
    model.eval()
    generator = torch.Generator().manual_seed(5)
    losses = [model(*batch(rows, size, generator))[1].item() for _ in range(30)]
    model.train()
    return sum(losses) / len(losses)


def show(model, tok, question):
    prompt = [tok.special["<|user|>"]] + tok.encode(question) + [tok.special["<|assistant|>"]]
    reply = model.generate(prompt, 60, temperature=0.5, eos_id=tok.special["<eos>"])
    model.train()
    return tok.decode(reply)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--config", default="model_v2_laptop.json")
    args = parser.parse_args()

    utf8_console()
    settings = load_settings()
    config = json.loads((ROOT / "config" / args.config).read_text())
    cfg = dict(config["train"], learning_rate=3e-4, min_lr=3e-5, warmup_steps=100)
    setup_device(settings["system"]["threads"])
    torch.manual_seed(settings["data"]["seed"])
    log = get_logger("finetune_v2")

    existing = latest_checkpoint("v2chat")
    if existing and not args.resume:
        sys.exit("A v2 chat model exists. Add --resume, or rename checkpoints\\v2chat.")
    if args.resume and not existing:
        sys.exit("Nothing to resume.")
    base = list_checkpoints("v2")
    if not base:
        sys.exit("Pretrain first: python training/pretrain_v2.py")
    source = existing or min(base, key=lambda p: load_checkpoint(p)["val_loss"])
    train = np.load(PROCESSED / "v2chat_train.npy", mmap_mode="r")
    val = np.load(PROCESSED / "v2chat_val.npy", mmap_mode="r")

    state = load_checkpoint(source)
    model = Nova2(**state["model_config"])
    model.load_state_dict(state["model"])
    optimizer = make_optimizer(model, cfg)
    step, seconds = 0, 0.0
    cfg["max_steps"] = args.steps or min(8000, len(train) // cfg["batch_size"])
    if existing:
        optimizer.load_state_dict(state["optimizer"])
        step, seconds = state["step"], state["train_seconds"]
        cfg["max_steps"] = args.steps or state["max_steps"]
    tok = BPETokenizer.load(ROOT / "tokenizer" / "bpe_4000.json")
    log.info(f"Loaded {source.parent.name}/{source.name} | {len(train):,} chats | step {step}/{cfg['max_steps']}")

    stay_awake()
    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    started, mark, running, seen, done = time.time(), time.time(), 0.0, 0, step
    val_loss = state["val_loss"] if existing else float("inf")

    def save():
        save_checkpoint("v2chat", {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                   "model_config": state["model_config"], "val_loss": val_loss,
                                   "max_steps": cfg["max_steps"], "train_seconds": seconds + time.time() - started},
                        cfg["keep"], settings["system"]["min_free_disk_gb"], log)

    model.train()
    while step < cfg["max_steps"] and not stop["now"]:
        step += 1
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, cfg)
        loss = model(*batch(train, cfg["batch_size"]))[1]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        running, seen = running + loss.item(), seen + 1
        if step % 50 == 0:
            log.info(f"step {step}/{cfg['max_steps']} | loss {running / seen:.3f} "
                     f"| {(time.time() - mark) / seen:.2f} s/step")
        if step % 500 == 0 or step == cfg["max_steps"]:
            val_loss = validate(model, val, cfg["batch_size"])
            log.info(f"VALIDATION {val_loss:.3f}")
            log_loss("v2chat", step, running / max(1, seen), val_loss, optimizer.param_groups[0]["lr"])
            save()
            done = step
            log.info("SAMPLE Q: What is water?  A: " + show(model, tok, "What is water?"))
            mark, running, seen = time.time(), 0.0, 0
    if step != done:
        val_loss = validate(model, val, cfg["batch_size"])
        save()
    log.info(f"Stopped at step {step}/{cfg['max_steps']}. Session: {(time.time() - started) / 60:.0f} min")


if __name__ == "__main__":
    main()
