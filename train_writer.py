"""Trains NOVA's writer model on every .txt in data/writer.
Usage: python train_writer.py --steps 4000        (first time)
       python train_writer.py --steps 6000 --resume
Your chat model is not touched."""
import argparse
import sys

from model.transformer import NovaModel
from training.dataset import PretrainData
from training.trainer import make_optimizer, train
from utils.checkpoint import latest_checkpoint, load_checkpoint
from utils.config import PROCESSED, ROOT, load_settings, utf8_console
from utils.device import setup_device
from utils.logger import get_logger

MODEL = {"vocab_size": 256, "n_layers": 3, "n_heads": 4, "embed_dim": 128, "context_length": 128,
         "dropout": 0.05}
TRAIN = {"batch_size": 32, "max_steps": 4000, "learning_rate": 0.003, "min_lr": 0.0002, "warmup_steps": 200,
         "weight_decay": 0.1, "grad_clip": 1.0, "log_interval": 50, "eval_interval": 500, "eval_batches": 20}


def build_data():
    """Joins your text files; the last 5% of each file is kept aside for validation."""
    files = sorted((ROOT / "data" / "writer").glob("*.txt"))
    if not files:
        sys.exit("No text in data\\writer. Run: python make_corpus.py")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED / "writer_train.bin", "wb") as train_file, open(PROCESSED / "writer_val.bin", "wb") as val_file:
        for path in files:
            text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip() + "\n"
            data = text.encode("utf-8")
            cut = data.rfind(b"\n", 0, int(len(data) * 0.95)) + 1 or int(len(data) * 0.95)
            train_file.write(data[:cut])
            val_file.write(data[cut:])
            print(f"  {path.name}: {len(data) / 1024:.0f} KB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=TRAIN["max_steps"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    utf8_console()
    settings = load_settings()
    settings["model"] = MODEL
    cfg = dict(TRAIN, max_steps=args.steps)
    setup_device(settings["system"]["threads"])

    latest = latest_checkpoint("writer")
    if latest and not args.resume:
        sys.exit("A writer model already exists. Add --resume, or rename checkpoints\\writer.")
    if args.resume and not latest:
        sys.exit("Nothing to resume. Run without --resume.")
    build_data()

    model = NovaModel(**MODEL)
    optimizer = make_optimizer(model, cfg)
    state = load_checkpoint(latest) if latest else None
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    train("writer", model, optimizer,
          PretrainData(PROCESSED / "writer_train.bin", MODEL["context_length"]),
          PretrainData(PROCESSED / "writer_val.bin", MODEL["context_length"]),
          cfg, settings, get_logger("writer"),
          start_step=state["step"] if state else 0,
          seconds_before=state["train_seconds"] if state else 0.0)


if __name__ == "__main__":
    main()
