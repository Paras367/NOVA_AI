"""Stage B: chat fine-tuning of NOVA's own checkpoint.  Usage: python training/finetune.py [--resume] [--steps N]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.transformer import NovaModel
from training.dataset import ChatData
from training.trainer import make_optimizer, train
from utils.checkpoint import latest_checkpoint, list_checkpoints, load_checkpoint
from utils.config import PROCESSED, load_settings, utf8_console
from utils.device import setup_device
from utils.logger import get_logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="continue fine-tuning")
    parser.add_argument("--steps", type=int, help="total steps (overrides settings.json)")
    args = parser.parse_args()

    utf8_console()
    settings = load_settings()
    cfg = dict(settings["finetune"])
    if args.steps:
        cfg["max_steps"] = args.steps
    setup_device(settings["system"]["threads"])
    torch.manual_seed(settings["data"]["seed"])
    log = get_logger("finetune")

    existing = latest_checkpoint("finetune")
    if existing and not args.resume:
        sys.exit("Chat checkpoints already exist. Use --resume, or rename checkpoints\\finetune to start fresh.")
    if args.resume:
        if not existing:
            sys.exit("Nothing to resume. Run without --resume.")
        source = existing
    else:
        base = list_checkpoints("pretrain")
        if not base:
            sys.exit("Pretrain first: python training/pretrain.py")
        source = min(base, key=lambda p: load_checkpoint(p)["val_loss"])

    state = load_checkpoint(source)
    if state["model_config"] != settings["model"]:
        sys.exit("Model settings differ from the checkpoint. Restore them first.")
    model = NovaModel(**settings["model"])
    model.load_state_dict(state["model"])
    optimizer = make_optimizer(model, cfg)
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
    log.info(f"Loaded NOVA checkpoint {source.parent.name}/{source.name}")

    context = settings["model"]["context_length"]
    train(
        "finetune", model, optimizer,
        ChatData(PROCESSED / "chat_train.bin", context),
        ChatData(PROCESSED / "chat_val.bin", context),
        cfg, settings, log,
        start_step=state["step"] if args.resume else 0,
        seconds_before=state["train_seconds"] if args.resume else 0.0,
    )


if __name__ == "__main__":
    main()
