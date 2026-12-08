"""Обучение и тестирование трёх свёрточных нейронных сетей."""
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from config import BATCH_SIZE, LEARNING_RATE, VALIDATION_BATCH_SIZE, VALIDATION_SPLIT, WEIGHT_DECAY, SEED
from src.data.cifar100_loader import TaskData
from src.evaluation.metrics import metric_values
from src.models.cnn_models import (SingleConvCNN, MultiConvCNN, FullCNN,
    batch_accuracy, logits_to_predictions, make_torch_targets, output_dim)
from src.training.ml_trainer import RunResult
from src.utils.seed import set_seed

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
    train_idx, val_idx = train_test_split(indices, test_size=VALIDATION_SPLIT, random_state=SEED, stratify=stratify)
    x = torch.tensor(task.X_train.transpose(0, 3, 1, 2), dtype=torch.float32) / 255.0
    x = (x - 0.5) / 0.5
    y = make_torch_targets(task, task.y_train)
    train_loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[val_idx], y[val_idx]), batch_size=VALIDATION_BATCH_SIZE, shuffle=False)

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
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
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
            {"epochs": epochs, "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
             "batch_size": BATCH_SIZE, "loss": loss_name},
            task.y_test, prediction, num_params, history
        ))
        print(f"  {name:27s} accuracy={accuracy:.4f}; {secondary_name}={secondary_value:.4f}; "
              f"parameters={num_params:,}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results
