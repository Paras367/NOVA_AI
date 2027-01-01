"""CPU setup, memory and disk checks. No CUDA assumed."""
import shutil
import psutil
import torch
from utils.config import ROOT


def setup_device(threads=0):
    if threads <= 0:
        threads = psutil.cpu_count(logical=False) or 2
    torch.set_num_threads(threads)
    return torch.device("cpu")


def memory_mb():
    return psutil.Process().memory_info().rss / 1024 ** 2


def free_ram_gb():
    return psutil.virtual_memory().available / 1024 ** 3


def free_disk_gb():
    return shutil.disk_usage(ROOT).free / 1024 ** 3


def require_disk(min_gb):
    free = free_disk_gb()
    if free < min_gb:
        raise RuntimeError(f"Only {free:.1f} GB disk free, need {min_gb} GB. Clear space and retry.")
