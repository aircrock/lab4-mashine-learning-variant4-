"""Фиксация генераторов случайных чисел и выбор устройства PyTorch."""
import os
import random
import numpy as np
import torch

def set_seed(seed: int = 42) -> None:
    """Фиксирует генераторы случайных чисел для воспроизводимости эксперимента."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

def get_device(preferred: str = "auto") -> torch.device:
    """Выбирает CUDA, MPS или CPU; можно явно задать устройство."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
