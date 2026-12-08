"""
Лабораторная работа: CIFAR-100, вариант 4.
Полный воспроизводимый конвейер: подготовка данных, классические ML-модели,
ансамбли, три CNN, метрики, матрицы ошибок, кривые обучения и отчёты.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR100

from sklearn.decomposition import PCA
from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, hamming_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
FOOD_CONTAINER_CLASSES = ["bottles", "bowls", "cans", "cups", "plates"]
MULTICLASS_CLASSES = ["bottles", "bowls", "cans"]
MULTILABEL_CLASSES = ["turtle", "snail", "bottles"]
MULTILABEL_NAMES = [
    "reptiles", "non-insect invertebrates", "food containers",
    "turtle", "snail", "bottles"
]


@dataclass
class TaskData:
    name: str
    title: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    train_description: str


@dataclass
class RunResult:
    task: str
    task_title: str
    model: str
    group: str
    accuracy: float
    secondary_name: str
    secondary_value: float
    train_seconds: float
    best_params: dict[str, Any]
    y_true: np.ndarray
    y_pred: np.ndarray
    num_params: int = 0
    history: dict[str, list[float]] | None = None


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


def build_tasks(train_images: np.ndarray, train_targets: np.ndarray,
                test_images: np.ndarray, test_targets: np.ndarray,
                class_names: list[str]) -> dict[str, TaskData]:
    """Формирует четыре задачи строго по таблице варианта 4."""
    class_to_id = {name: i for i, name in enumerate(class_names)}
    food_ids = np.array([class_to_id[x] for x in FOOD_CONTAINER_CLASSES])
    rng = np.random.default_rng(SEED)

    # 1. Бинарная задача: весь суперкласс food containers против остальных.
    positive = np.flatnonzero(np.isin(train_targets, food_ids))
    negative = np.flatnonzero(~np.isin(train_targets, food_ids))
    negative_sample = rng.choice(negative, size=len(positive), replace=False)
    binary_idx = np.concatenate([positive, negative_sample])
    rng.shuffle(binary_idx)
    y_binary_train = np.isin(train_targets[binary_idx], food_ids).astype(np.int64)
    y_binary_test = np.isin(test_targets, food_ids).astype(np.int64)
    tasks = {
        "binary": TaskData(
            "binary", "Бинарная классификация: food containers против остальных",
            train_images[binary_idx], test_images, y_binary_train, y_binary_test,
            ["other classes", "food containers"],
            f"Обучение: сбалансированная выборка {len(positive)} положительных + "
            f"{len(positive)} отрицательных изображений; тест: все {len(test_targets)} изображений CIFAR-100."
        )
    }

    # 2. Категориальные метки и 3. One-hot: один и тот же набор трёх классов.
    multi_ids = np.array([class_to_id[x] for x in MULTICLASS_CLASSES])
    train_mask = np.isin(train_targets, multi_ids)
    test_mask = np.isin(test_targets, multi_ids)
    id_to_label = {class_to_id[name]: i for i, name in enumerate(MULTICLASS_CLASSES)}
    y_cat_train = np.array([id_to_label[int(v)] for v in train_targets[train_mask]], dtype=np.int64)
    y_cat_test = np.array([id_to_label[int(v)] for v in test_targets[test_mask]], dtype=np.int64)
    tasks["multiclass_cat"] = TaskData(
        "multiclass_cat", "Многоклассовая классификация: категориальные метки",
        train_images[train_mask], test_images[test_mask], y_cat_train, y_cat_test,
        MULTICLASS_CLASSES.copy(),
        "Обучение: 500 изображений каждого из трёх классов (1500 всего); "
        "тест: 100 изображений каждого класса (300 всего)."
    )
    tasks["multiclass_onehot"] = TaskData(
        "multiclass_onehot", "Многоклассовая классификация: one-hot кодирование",
        train_images[train_mask], test_images[test_mask],
        np.eye(3, dtype=np.int64)[y_cat_train], np.eye(3, dtype=np.int64)[y_cat_test],
        MULTICLASS_CLASSES.copy(),
        "Тот же набор изображений, что и в категориальной задаче; метки представлены "
        "векторами [1,0,0], [0,1,0], [0,0,1]."
    )

    # 4. Многометочная задача: по два активных признака (суперкласс + точный класс).
    ml_ids = np.array([class_to_id[x] for x in MULTILABEL_CLASSES])
    ml_train_mask = np.isin(train_targets, ml_ids)
    ml_test_mask = np.isin(test_targets, ml_ids)

    def encode_pairs(targets: np.ndarray) -> np.ndarray:
        out = np.zeros((len(targets), 6), dtype=np.int64)
        mapping = {
            class_to_id["turtle"]: (0, 3),
            class_to_id["snail"]: (1, 4),
            class_to_id["bottles"]: (2, 5),
        }
        for row, target in enumerate(targets):
            superclass_col, fine_col = mapping[int(target)]
            out[row, superclass_col] = 1
            out[row, fine_col] = 1
        return out

    tasks["multilabel"] = TaskData(
        "multilabel", "Многометочная классификация: суперкласс и точный класс",
        train_images[ml_train_mask], test_images[ml_test_mask],
        encode_pairs(train_targets[ml_train_mask]), encode_pairs(test_targets[ml_test_mask]),
        MULTILABEL_NAMES.copy(),
        "Обучение: 500 изображений каждого из turtle, snail и bottles (1500 всего); "
        "тест: 100 изображений каждого класса (300 всего). Каждый целевой вектор содержит "
        "две единицы: суперкласс и соответствующий точный класс."
    )
    return tasks


def color_histograms(images: np.ndarray, bins: int = 16) -> np.ndarray:
    rows = []
    for image in images:
        parts = []
        for channel in range(3):
            hist, _ = np.histogram(image[:, :, channel], bins=bins, range=(0, 256))
            parts.extend((hist / max(1, hist.sum())).tolist())
        rows.append(parts)
    return np.asarray(rows, dtype=np.float32)


def extract_ml_features(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PCA по нормализованным пикселям + нормированные RGB-гистограммы."""
    flat_train = X_train.reshape(len(X_train), -1).astype(np.float32) / 255.0
    flat_test = X_test.reshape(len(X_test), -1).astype(np.float32) / 255.0
    scaler = StandardScaler()
    flat_train = scaler.fit_transform(flat_train)
    flat_test = scaler.transform(flat_test)
    n_components = min(32, len(X_train) - 1)
    pca = PCA(n_components=n_components, random_state=SEED, svd_solver="randomized")
    pca_train = pca.fit_transform(flat_train)
    pca_test = pca.transform(flat_test)

    hist_scaler = StandardScaler()
    hist_train = hist_scaler.fit_transform(color_histograms(X_train))
    hist_test = hist_scaler.transform(color_histograms(X_test))
    return np.hstack([pca_train, hist_train]).astype(np.float32), np.hstack([pca_test, hist_test]).astype(np.float32)


def model_specs(quick: bool) -> list[tuple[str, Any, dict[str, list[Any]]]]:
    if quick:
        return [
            ("KNN", KNeighborsClassifier(), {"n_neighbors": [3, 5], "weights": ["distance"]}),
            ("SVM", SVC(), {"C": [1.0, 3.0], "kernel": ["rbf"], "gamma": ["scale"]}),
            ("DecisionTree", DecisionTreeClassifier(random_state=SEED),
             {"max_depth": [12, None], "min_samples_leaf": [1, 3]}),
            ("RandomForest", RandomForestClassifier(random_state=SEED, n_jobs=1),
             {"n_estimators": [100], "max_depth": [20, None]}),
            ("Bagging", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED),
                                           random_state=SEED, n_jobs=1),
             {"n_estimators": [20], "max_samples": [0.8, 1.0]}),
            ("GradientBoosting (HistGB)", HistGradientBoostingClassifier(random_state=SEED),
             {"max_iter": [80], "max_leaf_nodes": [15, 31], "learning_rate": [0.1]}),
        ]
    return [
        ("KNN", KNeighborsClassifier(),
         {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"], "p": [1, 2]}),
        ("SVM", SVC(),
         {"C": [0.5, 1.0, 3.0, 5.0], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"]}),
        ("DecisionTree", DecisionTreeClassifier(random_state=SEED),
         {"max_depth": [8, 12, 20, None], "min_samples_leaf": [1, 2, 4],
          "criterion": ["gini", "entropy"]}),
        ("RandomForest", RandomForestClassifier(random_state=SEED, n_jobs=1),
         {"n_estimators": [100, 200], "max_depth": [15, 25, None], "min_samples_leaf": [1, 2]}),
        ("Bagging", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED),
                                      random_state=SEED, n_jobs=1),
         {"n_estimators": [30, 50], "max_samples": [0.7, 0.9, 1.0]}),
        ("GradientBoosting (HistGB)", HistGradientBoostingClassifier(random_state=SEED),
         {"max_iter": [100, 160], "max_leaf_nodes": [15, 31], "learning_rate": [0.05, 0.1]}),
    ]


def prediction_for_task(model: Any, X: np.ndarray, task: str) -> np.ndarray:
    if task == "multiclass_onehot":
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X)
        else:
            scores = model.predict_proba(X)
        idx = np.argmax(scores, axis=1)
        return np.eye(3, dtype=np.int64)[idx]
    return np.asarray(model.predict(X))


def metric_values(task: str, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, str, float]:
    accuracy = float(accuracy_score(y_true, y_pred))
    if task == "binary":
        return accuracy, "F1 positive", float(f1_score(y_true, y_pred, zero_division=0))
    if task in ("multiclass_cat", "multiclass_onehot"):
        yt = y_true.argmax(axis=1) if y_true.ndim == 2 else y_true
        yp = y_pred.argmax(axis=1) if y_pred.ndim == 2 else y_pred
        return accuracy, "Macro F1", float(f1_score(yt, yp, average="macro", zero_division=0))
    return accuracy, "Hamming accuracy", float(1.0 - hamming_loss(y_true, y_pred))


def train_classical(task: TaskData, X_train: np.ndarray, X_test: np.ndarray,
                    quick: bool) -> list[RunResult]:
    results = []
    cv = 2 if quick else 3
    for name, base_estimator, grid in model_specs(quick):
        start = time.perf_counter()
        if task.name == "multiclass_onehot":
            estimator = OneVsRestClassifier(base_estimator)
            grid = {f"estimator__{key}": values for key, values in grid.items()}
        elif task.name == "multilabel":
            estimator = MultiOutputClassifier(base_estimator)
            grid = {f"estimator__{key}": values for key, values in grid.items()}
        else:
            estimator = base_estimator

        search = GridSearchCV(
            estimator, grid, scoring="accuracy",
            cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEED)
                if task.y_train.ndim == 1 else cv,
            n_jobs=2, refit=True, error_score="raise"
        )
        search.fit(X_train, task.y_train)
        prediction = prediction_for_task(search.best_estimator_, X_test, task.name)
        accuracy, secondary_name, secondary_value = metric_values(task.name, task.y_test, prediction)
        results.append(RunResult(
            task.name, task.title, name, "Classical / ensemble ML",
            accuracy, secondary_name, secondary_value, time.perf_counter() - start,
            search.best_params_, task.y_test, prediction
        ))
        print(f"  {name:27s} accuracy={accuracy:.4f}; {secondary_name}={secondary_value:.4f}; "
              f"best={search.best_params_}", flush=True)
    return results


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


def train_cnn(task: TaskData, epochs: int, device: torch.device) -> list[RunResult]:
    if task.name == "binary":
        stratify = task.y_train
    elif task.name == "multilabel":
        stratify = task.y_train[:, 3:].argmax(axis=1)
    elif task.name == "multiclass_onehot":
        stratify = task.y_train.argmax(axis=1)
    else:
        stratify = task.y_train

    indices = np.arange(len(task.X_train))
    train_idx, val_idx = train_test_split(indices, test_size=0.15, random_state=SEED, stratify=stratify)
    x = torch.tensor(task.X_train.transpose(0, 3, 1, 2), dtype=torch.float32) / 255.0
    x = (x - 0.5) / 0.5
    y = make_torch_targets(task, task.y_train)
    train_loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[val_idx], y[val_idx]), batch_size=128, shuffle=False)

    if task.name == "binary":
        criterion: nn.Module = nn.BCEWithLogitsLoss()
        loss_name = "BCEWithLogitsLoss"
    elif task.name == "multiclass_cat":
        criterion = nn.CrossEntropyLoss()
        loss_name = "CrossEntropyLoss"
    else:
        criterion = nn.BCEWithLogitsLoss()
        loss_name = "BCEWithLogitsLoss"

    architectures = [
        ("CNN_SingleConv", SingleConvCNN),
        ("CNN_MultiConv", MultiConvCNN),
        ("CNN_Full_Pool_BN", FullCNN),
    ]
    results = []
    for name, architecture in architectures:
        set_seed(SEED)
        model = architecture(output_dim(task)).to(device)
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        start = time.perf_counter()

        for epoch in range(epochs):
            model.train()
            train_loss_sum = 0.0
            train_correct = 0
            train_count = 0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(xb)
                train_correct += batch_accuracy(logits, yb, task.name)
                train_count += len(xb)

            model.eval()
            val_loss_sum = 0.0
            val_correct = 0
            val_count = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    val_loss_sum += float(loss.item()) * len(xb)
                    val_correct += batch_accuracy(logits, yb, task.name)
                    val_count += len(xb)

            history["train_loss"].append(train_loss_sum / train_count)
            history["val_loss"].append(val_loss_sum / val_count)
            history["train_acc"].append(train_correct / train_count)
            history["val_acc"].append(val_correct / val_count)
            print(f"    {name}: epoch {epoch + 1}/{epochs}, "
                  f"train_loss={history['train_loss'][-1]:.4f}, "
                  f"val_loss={history['val_loss'][-1]:.4f}, "
                  f"val_accuracy={history['val_acc'][-1]:.4f}", flush=True)

        test_x = torch.tensor(task.X_test.transpose(0, 3, 1, 2), dtype=torch.float32) / 255.0
        test_x = (test_x - 0.5) / 0.5
        test_loader = DataLoader(TensorDataset(test_x), batch_size=128, shuffle=False)
        logits_list = []
        model.eval()
        with torch.no_grad():
            for (xb,) in test_loader:
                logits_list.append(model(xb.to(device)).cpu())
        all_logits = torch.cat(logits_list, dim=0)
        prediction = logits_to_predictions(all_logits, task.name)
        accuracy, secondary_name, secondary_value = metric_values(task.name, task.y_test, prediction)
        results.append(RunResult(
            task.name, task.title, name, "CNN", accuracy, secondary_name, secondary_value,
            time.perf_counter() - start,
            {"epochs": epochs, "optimizer": "AdamW", "learning_rate": 0.001,
             "batch_size": 64, "loss": loss_name},
            task.y_test, prediction, num_params, history
        ))
        print(f"  {name:27s} accuracy={accuracy:.4f}; {secondary_name}={secondary_value:.4f}; "
              f"parameters={num_params:,}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def class_indices(task: TaskData, y: np.ndarray) -> np.ndarray:
    if task.name == "multiclass_onehot":
        return y.argmax(axis=1)
    if task.name == "multilabel":
        return y[:, 3:].argmax(axis=1)
    return y


def plot_confusion(task: TaskData, result: RunResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if task.name == "multilabel":
        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        for i, ax in enumerate(axes.flat):
            cm = confusion_matrix(result.y_true[:, i], result.y_pred[:, i], labels=[0, 1])
            ax.imshow(cm, cmap="Blues")
            ax.set_title(task.class_names[i])
            ax.set_xlabel("Предсказано")
            ax.set_ylabel("Факт")
            ax.set_xticks([0, 1], ["0", "1"])
            ax.set_yticks([0, 1], ["0", "1"])
            for (r, c), value in np.ndenumerate(cm):
                ax.text(c, r, str(value), ha="center", va="center")
        fig.suptitle(f"Матрицы ошибок по меткам — {result.model}", fontsize=12)
        fig.tight_layout()
    else:
        yt = class_indices(task, result.y_true)
        yp = class_indices(task, result.y_pred)
        labels = list(range(len(task.class_names))) if task.name != "binary" else [0, 1]
        cm = confusion_matrix(yt, yp, labels=labels)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(task.class_names)), task.class_names, rotation=30, ha="right")
        ax.set_yticks(range(len(task.class_names)), task.class_names)
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        ax.set_title(f"Матрица ошибок — {result.model}")
        fig.colorbar(im, ax=ax)
        for (r, c), value in np.ndenumerate(cm):
            ax.text(c, r, str(value), ha="center", va="center")
        fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def create_task_plots(task: TaskData, results: list[RunResult], root: Path) -> None:
    task_dir = root / task.name
    cm_dir = task_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        safe = result.model.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plot_confusion(task, result, cm_dir / f"cm_{safe}.png")

    ordered = sorted(results, key=lambda x: x.accuracy)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([r.model for r in ordered], [r.accuracy for r in ordered])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Test Accuracy")
    ax.set_title(f"Сравнение точности — {task.title}")
    ax.grid(axis="x", alpha=0.25)
    for i, r in enumerate(ordered):
        ax.text(min(r.accuracy + 0.01, 0.93), i, f"{r.accuracy:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(task_dir / "accuracy_comparison.png", dpi=150)
    plt.close(fig)

    cnn = [r for r in results if r.group == "CNN"]
    if cnn:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for r in cnn:
            ep = range(1, len(r.history["train_loss"]) + 1)
            axes[0].plot(ep, r.history["train_loss"], "--", label=f"{r.model} train")
            axes[0].plot(ep, r.history["val_loss"], label=f"{r.model} val")
            axes[1].plot(ep, r.history["train_acc"], "--", label=f"{r.model} train")
            axes[1].plot(ep, r.history["val_acc"], label=f"{r.model} val")
        axes[0].set_title("Loss по эпохам")
        axes[0].set_xlabel("Эпоха")
        axes[1].set_title("Accuracy по эпохам")
        axes[1].set_xlabel("Эпоха")
        for ax in axes:
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(task_dir / "cnn_learning_curves.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([r.model for r in cnn], [r.num_params for r in cnn])
        ax.set_ylabel("Обучаемые параметры")
        ax.set_title("Сравнение числа параметров CNN")
        ax.tick_params(axis="x", rotation=15)
        for i, r in enumerate(cnn):
            ax.text(i, r.num_params, f"{r.num_params:,}", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        fig.savefig(task_dir / "cnn_parameters_comparison.png", dpi=150)
        plt.close(fig)


def interpretation(model: str) -> str:
    if "Full_Pool_BN" in model:
        return ("Сеть сочетает свёртки, Batch Normalization, pooling и Dropout: "
                "извлекает иерархические признаки и ограничивает переобучение.")
    if "MultiConv" in model:
        return ("Несколько свёрточных слоёв позволяют выделять признаки разных уровней, "
                "но отсутствие pooling/нормализации может ухудшать обобщение.")
    if "SingleConv" in model:
        return ("Один свёрточный слой извлекает преимущественно простые локальные признаки; "
                "выразительность модели ограничена.")
    if model == "SVM":
        return ("SVM строит нелинейную границу в пространстве PCA и цветовых гистограмм; "
                "качество зависит от выбранного ядра и параметра регуляризации.")
    if model == "KNN":
        return ("KNN опирается на расстояния между векторами признаков и чувствителен "
                "к шуму и потере пространственной структуры при векторизации.")
    if model == "DecisionTree":
        return ("Одиночное дерево может переобучаться и формирует последовательность "
                "осевых разбиений, ограниченно описывающих визуальные признаки.")
    if model == "RandomForest":
        return ("Случайный лес усредняет множество деревьев и снижает дисперсию, "
                "однако зависит от информативности подготовленных признаков.")
    if model == "Bagging":
        return ("Бэггинг уменьшает нестабильность базовых деревьев за счёт обучения "
                "на разных bootstrap-подвыборках.")
    return ("Градиентный бустинг последовательно исправляет ошибки предыдущих деревьев "
            "и моделирует нелинейные зависимости в признаках.")


def write_reports(tasks: dict[str, TaskData], all_results: dict[str, list[RunResult]],
                  results_dir: Path, epochs: int, device: str) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for task_name, results in all_results.items():
        for r in results:
            rows.append({
                "task": task_name, "model_group": r.group, "model": r.model,
                "test_accuracy": r.accuracy, "secondary_metric": r.secondary_name,
                "secondary_value": r.secondary_value, "train_seconds": r.train_seconds,
                "cnn_trainable_parameters": r.num_params if r.group == "CNN" else "",
                "best_parameters": json.dumps(r.best_params, ensure_ascii=False, default=str)
            })
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "summary_metrics.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Отчёт по лабораторной работе: классификация изображений CIFAR-100",
        "",
        "**Вариант 4.**",
        "",
        "## 1. Цель работы",
        "Сравнить одиночные методы машинного обучения, ансамблевые алгоритмы и свёрточные "
        "нейронные сети для классификации изображений CIFAR-100.",
        "",
        "## 2. Постановка задач варианта 4",
        "- **Бинарная классификация:** суперкласс food containers (bottles, bowls, cans, cups, plates) "
        "против остальных 95 классов.",
        "- **Многоклассовая классификация:** bottles, bowls, cans; реализованы категориальные и one-hot метки.",
        "- **Многометочная классификация:** одновременное определение суперкласса и точного класса: "
        "turtle → reptiles, snail → non-insect invertebrates, bottles → food containers. "
        "Целевой вектор содержит 6 бинарных признаков; у каждого целевого изображения активны две метки.",
        "",
        "## 3. Данные и предварительная обработка",
        "Используется официальный CIFAR-100: 50 000 обучающих и 10 000 тестовых цветных изображений "
        "размера 32×32. Для классических ML-моделей пиксели масштабируются, сжимаются PCA до 32 компонент, "
        "после чего объединяются с RGB-гистограммами (16 bins на канал). Преобразования обучаются только "
        "на тренировочной части. CNN получают изображения напрямую после нормализации.",
        "",
        "Для бинарной задачи обучающая выборка сбалансирована: все 2 500 положительных примеров "
        "суперкласса food containers и 2 500 случайных отрицательных примеров. Тестирование выполняется "
        "на исходной полной тестовой выборке CIFAR-100. Для двух многоклассовых задач и multilabel "
        "используются все доступные изображения выбранных классов: 1 500 train и 300 test.",
        "",
        "## 4. Методы",
        "Одиночные методы: KNN, SVM, Decision Tree. Ансамбли: Random Forest, Bagging, "
        "HistGradientBoostingClassifier (градиентный бустинг). Для классических моделей выполняется "
        "GridSearchCV. CNN: одиночная свёртка; несколько свёрточных слоёв; свёрточные блоки с BatchNorm, "
        "MaxPooling и Dropout. Нейросети обучаются оптимизатором AdamW; для бинарной и многометочной "
        "задач и one-hot используется BCEWithLogitsLoss, для категориальной — CrossEntropyLoss.",
        "",
        f"Параметры запуска: {epochs} эпох CNN, устройство {device}, random seed = {SEED}.",
        "",
        "## 5. Результаты",
        "",
        "| Задача | Метод | Test Accuracy | Доп. метрика | Значение | Время, с |",
        "|---|---|---:|---|---:|---:|"
    ]
    for r in rows:
        lines.append(f"| {r['task']} | {r['model']} | {r['test_accuracy']:.4f} | "
                     f"{r['secondary_metric']} | {r['secondary_value']:.4f} | {r['train_seconds']:.1f} |")

    lines += ["", "## 6. Сравнение CNN", ""]
    for task_name, results in all_results.items():
        cnn = [r for r in results if r.group == "CNN"]
        if cnn:
            lines += [f"### {task_name}", "", "| Архитектура | Параметры | Test Accuracy |",
                      "|---|---:|---:|"]
            for r in cnn:
                lines.append(f"| {r.model} | {r.num_params:,} | {r.accuracy:.4f} |")
            lines.append("")

    lines += ["## 7. Наилучшие и наихудшие методы", ""]
    for task_name, results in all_results.items():
        ordered = sorted(results, key=lambda r: r.accuracy)
        if not ordered:
            continue
        worst, best = ordered[0], ordered[-1]
        lines += [
            f"### {tasks[task_name].title}",
            f"- **Лучший метод:** {best.model}, Test Accuracy = {best.accuracy:.4f}. "
            f"{interpretation(best.model)}",
            f"- **Худший метод:** {worst.model}, Test Accuracy = {worst.accuracy:.4f}. "
            f"{interpretation(worst.model)}",
            f"- Матрицы ошибок, диаграмма сравнения и кривые обучения находятся в каталоге plots/{task_name}/.",
            ""
        ]

    lines += [
        "## 8. Вывод",
        "Качество методов сравнивается по Test Accuracy; для бинарной задачи дополнительно "
        "приведён F1 положительного класса, для многоклассовых — Macro F1, для multilabel — "
        "Hamming accuracy. Accuracy multilabel является subset accuracy: пример считается "
        "верно классифицированным, только если правильно предсказаны все шесть меток. "
        "При интерпретации бинарной задачи следует учитывать, что тестовая выборка сохраняет "
        "естественный дисбаланс CIFAR-100, тогда как обучение сбалансировано.",
        "",
        "Результаты получены запуском конвейера на CIFAR-100; случайные состояния фиксированы."
    ]
    (results_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # PDF-версия отчёта с русским шрифтом и графиками.
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
        from xml.sax.saxutils import escape

        font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        pdfmetrics.registerFont(TTFont("DejaVu", str(font_path)))
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(name="RuTitle", parent=styles["Title"], fontName="DejaVu",
                                  fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=12))
        styles.add(ParagraphStyle(name="RuH1", parent=styles["Heading1"], fontName="DejaVu",
                                  fontSize=13, leading=16, spaceBefore=10, spaceAfter=6))
        styles.add(ParagraphStyle(name="RuBody", parent=styles["BodyText"], fontName="DejaVu",
                                  fontSize=8.5, leading=12, spaceAfter=5))
        story = [
            Paragraph("Отчёт по лабораторной работе<br/>Классификация изображений CIFAR-100", styles["RuTitle"]),
            Paragraph("Вариант 4", styles["RuH1"]),
            Paragraph("Цель работы — сравнить одиночные и ансамблевые методы ML, а также три архитектуры CNN.", styles["RuBody"]),
            Paragraph("Постановка задач", styles["RuH1"]),
            Paragraph("Бинарная: food containers против остальных классов. Многоклассовая: bottles, bowls, cans "
                      "(категориальные и one-hot метки). Многометочная: turtle/reptiles, snail/non-insect "
                      "invertebrates, bottles/food containers; целевой вектор содержит шесть признаков.", styles["RuBody"]),
            Paragraph("Данные и методы", styles["RuH1"]),
            Paragraph("CIFAR-100 содержит 50 000 обучающих и 10 000 тестовых изображений 32×32. Для ML "
                      "использованы StandardScaler, PCA (32 компоненты) и RGB-гистограммы. Гиперпараметры "
                      "подбираются GridSearchCV. CNN обучаются AdamW; число эпох: " + str(epochs) +
                      "; устройство: " + escape(device) + ".", styles["RuBody"]),
            Paragraph("Результаты", styles["RuH1"])
        ]
        for task_name, results in all_results.items():
            story.append(Paragraph(escape(tasks[task_name].title), styles["RuH1"]))
            data = [["Метод", "Accuracy", "Доп. метрика", "Значение", "Время, с"]]
            for r in results:
                data.append([r.model, f"{r.accuracy:.4f}", r.secondary_name,
                             f"{r.secondary_value:.4f}", f"{r.train_seconds:.1f}"])
            table = Table(data, repeatRows=1, colWidths=[48*mm, 20*mm, 34*mm, 20*mm, 20*mm])
            table.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), "DejaVu"),
                ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f1")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
            ]))
            story += [table, Spacer(1, 5*mm)]
            best = max(results, key=lambda r: r.accuracy)
            worst = min(results, key=lambda r: r.accuracy)
            story.append(Paragraph(
                f"Лучший метод: {escape(best.model)} ({best.accuracy:.4f}). "
                f"Худший метод: {escape(worst.model)} ({worst.accuracy:.4f}).",
                styles["RuBody"]))
            chart = results_dir / "plots" / task_name / "accuracy_comparison.png"
            if chart.exists():
                story.append(Image(str(chart), width=165*mm, height=94*mm))
            curves = results_dir / "plots" / task_name / "cnn_learning_curves.png"
            if curves.exists():
                story.append(Image(str(curves), width=165*mm, height=64*mm))
        story += [
            PageBreak(),
            Paragraph("Выводы", styles["RuH1"]),
            Paragraph("Наилучший и наихудший методы определяются отдельно для каждой постановки "
                      "по тестовой Accuracy. Для бинарной задачи дополнительно анализируется F1 "
                      "положительного класса, для многоклассовых — Macro F1, для multilabel — "
                      "Hamming accuracy и точное совпадение полного вектора меток (subset accuracy). "
                      "Матрицы ошибок всех моделей сохранены в каталоге plots каждого эксперимента.",
                      styles["RuBody"])
        ]
        pdf = SimpleDocTemplate(str(results_dir / "report.pdf"), pagesize=A4,
                                rightMargin=15*mm, leftMargin=15*mm, topMargin=15*mm, bottomMargin=15*mm)
        pdf.build(story)
    except Exception as exc:
        print(f"Предупреждение: PDF не создан ({exc}); Markdown-отчёт сохранён.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-100, лабораторная работа, вариант 4")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--quick", action="store_true", help="Сокращённая сетка гиперпараметров и 2-fold CV")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--tasks", nargs="+",
                        choices=["binary", "multiclass_cat", "multiclass_onehot", "multilabel"],
                        default=["binary", "multiclass_cat", "multiclass_onehot", "multilabel"])
    args = parser.parse_args()
    set_seed()
    epochs = args.epochs if args.epochs is not None else (3 if args.quick else 15)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("Загрузка CIFAR-100 (при первом запуске датасет будет скачан)...", flush=True)
    train_set = CIFAR100(root=args.data_dir, train=True, download=True)
    test_set = CIFAR100(root=args.data_dir, train=False, download=True)
    train_images = np.asarray(train_set.data)
    test_images = np.asarray(test_set.data)
    train_targets = np.asarray(train_set.targets, dtype=np.int64)
    test_targets = np.asarray(test_set.targets, dtype=np.int64)
    tasks = build_tasks(train_images, train_targets, test_images, test_targets, train_set.classes)
    tasks = {name: task for name, task in tasks.items() if name in args.tasks}

    print(f"Устройство CNN: {device}; эпох: {epochs}; quick={args.quick}", flush=True)
    all_results: dict[str, list[RunResult]] = {}
    output_dir = Path(args.output_dir)
    plots_dir = output_dir / "plots"

    for task_name, task in tasks.items():
        print(f"\n=== {task.title} ===", flush=True)
        print(task.train_description, flush=True)
        X_train_feat, X_test_feat = extract_ml_features(task.X_train, task.X_test)
        classical_results = train_classical(task, X_train_feat, X_test_feat, args.quick)
        cnn_results = train_cnn(task, epochs, device)
        results = classical_results + cnn_results
        all_results[task_name] = results
        create_task_plots(task, results, plots_dir)

    write_reports(tasks, all_results, output_dir, epochs, str(device))
    print(f"\nГотово. Отчёты: {output_dir / 'report.md'} и {output_dir / 'report.pdf'}", flush=True)
    print(f"Сводная таблица: {output_dir / 'summary_metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
