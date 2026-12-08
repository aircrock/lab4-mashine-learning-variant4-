"""Метрики качества для классификационных задач."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, hamming_loss
from src.data.cifar100_loader import TaskData

def metric_values(task: str, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, str, float]:
    accuracy = float(accuracy_score(y_true, y_pred))
    if task == "binary":
        return accuracy, "F1 positive", float(f1_score(y_true, y_pred, zero_division=0))
    if task in ("multiclass_cat", "multiclass_onehot"):
        yt = y_true.argmax(axis=1) if y_true.ndim == 2 else y_true
        yp = y_pred.argmax(axis=1) if y_pred.ndim == 2 else y_pred
        return accuracy, "Macro F1", float(f1_score(yt, yp, average="macro", zero_division=0))
    return accuracy, "Hamming accuracy", float(1.0 - hamming_loss(y_true, y_pred))

def class_indices(task: TaskData, y: np.ndarray) -> np.ndarray:
    if task.name == "multiclass_onehot":
        return y.argmax(axis=1)
    if task.name == "multilabel":
        return y[:, 3:].argmax(axis=1)
    return y
