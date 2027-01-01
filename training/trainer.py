"""One training loop, shared by pretraining and fine-tuning."""
import math
import signal
import time
import torch
from utils.checkpoint import save_checkpoint
from utils.device import free_ram_gb, memory_mb
from utils.logger import log_loss


def learning_rate(step, cfg):
    """Linear warmup, then cosine decay."""
    if step <= cfg["warmup_steps"]:
        return cfg["learning_rate"] * step / max(1, cfg["warmup_steps"])
    progress = min(1.0, (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"]))
    return cfg["min_lr"] + 0.5 * (cfg["learning_rate"] - cfg["min_lr"]) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def validate(model, data, cfg):
    model.eval()
    generator = torch.Generator().manual_seed(123)   # same batches every time, fair comparison
    total, count = 0.0, 0
    for _ in range(cfg["eval_batches"]):
        x, y = data.batch(cfg["batch_size"], generator)
        tokens = int((y != -100).sum())
        if tokens:
            total += model(x, y)[1].item() * tokens
            count += tokens
    model.train()
    return total / max(1, count)


def make_optimizer(model, cfg):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg["weight_decay"]},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg["learning_rate"])


def train(stage, model, optimizer, train_data, val_data, cfg, settings, log,
          start_step=0, seconds_before=0.0):
    system = settings["system"]
    stop = {"now": False}

    def request_stop(*_):
        stop["now"] = True
        print("\nStopping safely after this step...")

    previous = signal.signal(signal.SIGINT, request_stop)
    log.info(f"Parameters: {model.count_parameters():,} | free RAM: {free_ram_gb():.1f} GB")
    if start_step >= cfg["max_steps"]:
        log.info(f"Already at step {start_step}. Pass --steps with a bigger number to continue.")
        signal.signal(signal.SIGINT, previous)
        return

    model.train()
    started = time.time()
    running, seen, step, last_saved = 0.0, 0, start_step, start_step
    val_loss = float("inf")

    def save():
        state = {
            "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "model_config": settings["model"], "val_loss": val_loss,
            "train_seconds": seconds_before + time.time() - started,
        }
        save_checkpoint(stage, state, system["keep_checkpoints"], system["min_free_disk_gb"], log)

    while step < cfg["max_steps"] and not stop["now"]:
        step += 1
        lr = learning_rate(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = train_data.batch(cfg["batch_size"])
        if not (y != -100).any():
            continue
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        running += loss.item()
        seen += 1

        if step % cfg["log_interval"] == 0:
            log.info(f"step {step}/{cfg['max_steps']} | loss {running / seen:.4f} | lr {lr:.6f} "
                     f"| RAM {memory_mb():.0f} MB")
        if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
            val_loss = validate(model, val_data, cfg)
            train_loss = running / max(1, seen)
            log.info(f"VALIDATION step {step} | val {val_loss:.4f} | perplexity {math.exp(min(val_loss, 20)):.1f}")
            log_loss(stage, step, train_loss, val_loss, lr)
            save()
            last_saved, running, seen = step, 0.0, 0

    if step != last_saved:
        val_loss = validate(model, val_data, cfg)
        save()
    signal.signal(signal.SIGINT, previous)
    log.info(f"Done at step {step}. This session: {(time.time() - started) / 60:.1f} min")
