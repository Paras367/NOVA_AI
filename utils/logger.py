"""Small logger: screen + logs/<name>.log, and a CSV for loss tracking."""
import csv
import logging
from utils.config import ROOT

LOG_DIR = ROOT / "logs"


def get_logger(name):
    LOG_DIR.mkdir(exist_ok=True)
    log = logging.getLogger(name)
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
        for handler in (logging.StreamHandler(), logging.FileHandler(LOG_DIR / f"{name}.log", encoding="utf-8")):
            handler.setFormatter(fmt)
            log.addHandler(handler)
    return log


def log_loss(stage, step, train_loss, val_loss, lr):
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"{stage}_loss.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["step", "train_loss", "val_loss", "lr"])
        writer.writerow([step, f"{train_loss:.4f}", f"{val_loss:.4f}", f"{lr:.6f}"])
