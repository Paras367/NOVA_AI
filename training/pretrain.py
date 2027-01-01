"""Stage A: pretraining from random weights.  Usage: python training/pretrain.py [--resume] [--steps N]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.transformer import NovaModel
from training.dataset import PretrainData
from training.trainer import make_optimizer, train
from utils.checkpoint import latest_checkpoint, load_checkpoint
from utils.config import PROCESSED, load_settings, utf8_console
from utils.device import setup_device
from utils.logger import get_logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="continue from the latest checkpoint")
    parser.add_argument("--steps", type=int, help="total steps (overrides settings.json)")
    args = parser.parse_args()

    utf8_console()
    settings = load_settings()
    cfg = dict(settings["pretrain"])
    if args.steps:
        cfg["max_steps"] = args.steps
    setup_device(settings["system"]["threads"])
    torch.manual_seed(settings["data"]["seed"])
    log = get_logger("pretrain")

    latest = latest_checkpoint("pretrain")
    if latest and not args.resume:
        sys.exit("Pretraining checkpoints already exist. Use --resume, or rename checkpoints\\pretrain "
                 "to start fresh.")
    if args.resume and not latest:
        sys.exit("Nothing to resume. Run without --resume.")

    state = load_checkpoint(latest) if latest else None
    if state and state["model_config"] != settings["model"]:
        sys.exit("Model settings differ from the checkpoint. Restore them or start fresh.")
    model = NovaModel(**settings["model"])
    optimizer = make_optimizer(model, cfg)
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        log.info(f"Resuming from {latest.name}")

    context = settings["model"]["context_length"]
    train(
        "pretrain", model, optimizer,
        PretrainData(PROCESSED / "pretrain_train.bin", context),
        PretrainData(PROCESSED / "pretrain_val.bin", context),
        cfg, settings, log,
        start_step=state["step"] if state else 0,
        seconds_before=state["train_seconds"] if state else 0.0,
    )


if __name__ == "__main__":
    main()
