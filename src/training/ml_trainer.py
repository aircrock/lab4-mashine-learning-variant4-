"""Обучение классических и ансамблевых моделей через GridSearchCV."""
from dataclasses import dataclass
import time
from typing import Any
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.multiclass import OneVsRestClassifier
from config import SEED
from src.data.cifar100_loader import TaskData
from src.evaluation.metrics import metric_values
from src.models.classical_ml import get_classical_model_specs
from src.models.ensemble_ml import get_ensemble_model_specs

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

def prediction_for_task(model: Any, X: np.ndarray, task: str) -> np.ndarray:
    if task == "multiclass_onehot":
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X)
        else:
            scores = model.predict_proba(X)
        idx = np.argmax(scores, axis=1)
        return np.eye(3, dtype=np.int64)[idx]
    return np.asarray(model.predict(X))

def train_classical(task: TaskData, X_train: np.ndarray, X_test: np.ndarray,
                    quick: bool) -> list[RunResult]:
    results = []
    cv = 2 if quick else 3
    specs = get_classical_model_specs(quick) + get_ensemble_model_specs(quick)
    for name, base_estimator, grid in specs:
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
