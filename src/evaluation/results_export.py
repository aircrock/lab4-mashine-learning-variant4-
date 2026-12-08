"""Экспорт сводных метрик экспериментов в CSV."""
import json
from pathlib import Path

import pandas as pd

from src.training.ml_trainer import RunResult


def write_summary_csv(
    all_results: dict[str, list[RunResult]],
    results_dir: Path,
) -> Path:
    """Сохраняет результаты всех задач в summary_metrics.csv."""
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for task_name, results in all_results.items():
        for result in results:
            rows.append({
                "task": task_name,
                "model_group": result.group,
                "model": result.model,
                "test_accuracy": result.accuracy,
                "secondary_metric": result.secondary_name,
                "secondary_value": result.secondary_value,
                "train_seconds": result.train_seconds,
                "cnn_trainable_parameters": (
                    result.num_params if result.group == "CNN" else ""
                ),
                "best_parameters": json.dumps(
                    result.best_params, ensure_ascii=False, default=str
                ),
            })

    columns = [
        "task",
        "model_group",
        "model",
        "test_accuracy",
        "secondary_metric",
        "secondary_value",
        "train_seconds",
        "cnn_trainable_parameters",
        "best_parameters",
    ]
    csv_path = results_dir / "summary_metrics.csv"
    pd.DataFrame(rows, columns=columns).to_csv(
        csv_path, index=False, encoding="utf-8-sig"
    )
    return csv_path
