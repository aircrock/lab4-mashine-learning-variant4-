"""Матрицы ошибок, кривые обучения и сравнительные графики."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import confusion_matrix
from src.data.cifar100_loader import TaskData
from src.training.ml_trainer import RunResult
from src.evaluation.metrics import class_indices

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
