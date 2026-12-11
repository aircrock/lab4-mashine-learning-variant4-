"""Три архитектуры CNN и функции преобразования целевых меток."""
import numpy as np
import torch
import torch.nn as nn
from src.data.cifar100_loader import TaskData

class SingleConvCNN(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(16 * 4 * 4, 64), nn.ReLU(inplace=True), nn.Linear(64, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiConvCNN(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 2 * 2, 128),
                                  nn.ReLU(inplace=True), nn.Linear(128, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class FullCNN(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.15),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.20),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128, 64), nn.ReLU(inplace=True),
                                  nn.Dropout(0.3), nn.Linear(64, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

def output_dim(task: TaskData) -> int:
    if task.name == "binary":
        return 1
    if task.name in ("multiclass_cat", "multiclass_onehot"):
        return 3
    return 6


def make_torch_targets(task: TaskData, y: np.ndarray) -> torch.Tensor:
    if task.name == "multiclass_cat":
        return torch.tensor(y, dtype=torch.long)
    if task.name == "binary":
        return torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
    return torch.tensor(y, dtype=torch.float32)


def logits_to_predictions(logits: torch.Tensor, task: str) -> np.ndarray:
    if task == "binary":
        return (torch.sigmoid(logits).reshape(-1) >= 0.5).long().cpu().numpy()
    if task == "multiclass_cat":
        return logits.argmax(dim=1).long().cpu().numpy()
    if task == "multiclass_onehot":
        idx = logits.argmax(dim=1).cpu().numpy()
        return np.eye(3, dtype=np.int64)[idx]
    return (torch.sigmoid(logits) >= 0.5).long().cpu().numpy()


def batch_accuracy(logits: torch.Tensor, targets: torch.Tensor, task: str) -> int:
    pred = logits_to_predictions(logits.detach(), task)
    truth = targets.detach().cpu().numpy()
    return int(np.sum(np.all(pred == truth, axis=1))) if pred.ndim == 2 else int(np.sum(pred == truth.reshape(-1)))
