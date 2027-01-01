"""Numbers plus real sample outputs.  Usage: python training/evaluation.py"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat.chat import load_model, reply_to
from tokenizer.byte_tokenizer import ByteTokenizer
from training.dataset import ChatData, PretrainData
from training.trainer import validate
from utils.checkpoint import load_checkpoint
from utils.config import CHECKPOINTS, PROCESSED, load_settings, utf8_console
from utils.device import memory_mb, setup_device

CHATS = [
    ["Hello!"], ["What is water?"], ["Explain gravity simply."],
    ["How do I print in Python?"], ["My name is Aman.", "What is my name?"],
]


def main():
    utf8_console()
    settings = load_settings()
    setup_device(settings["system"]["threads"])
    model, stage, name = load_model()
    state = load_checkpoint(CHECKPOINTS / stage / name)
    cfg = settings[stage]
    context = model.context_length

    print(f"Checkpoint    : {stage}/{name}")
    print(f"Parameters    : {model.count_parameters():,}")
    print(f"Training time : {state['train_seconds'] / 60:.1f} min (this stage)")
    kind = PretrainData if stage == "pretrain" else ChatData
    prefix = "pretrain" if stage == "pretrain" else "chat"
    for split in ("train", "val"):
        data = kind(PROCESSED / f"{prefix}_{split}.bin", context)
        loss = validate(model, data, cfg)
        model.eval()
        print(f"{split:<5} loss    : {loss:.4f} | perplexity {math.exp(min(loss, 20)):.1f}")

    tokenizer = ByteTokenizer()
    gen = settings["generation"]
    print("\n--- Text generation ---")
    print("Water is" + tokenizer.decode(model.generate(tokenizer.encode("Water is"), 100,
                                                      gen["temperature"], gen["top_k"], gen["top_p"])))
    print("\n--- Chat tests ---")
    for turns in CHATS:
        history = []
        for message in turns:
            answer = reply_to(model, tokenizer, history, message, gen)
            print(f"You : {message}\nNOVA: {answer}\n")
            history.append((message, answer or ""))
    print(f"Process memory: {memory_mb():.0f} MB")
    print("Low loss is not proof of intelligence. Read the replies and judge them yourself.")


if __name__ == "__main__":
    main()
