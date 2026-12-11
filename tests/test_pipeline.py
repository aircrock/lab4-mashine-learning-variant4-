"""Smoke-тесты основных компонентов пайплайна варианта 4 без скачивания CIFAR-100."""
import numpy as np
import torch
from config import FOOD_CONTAINER_CLASSES, MULTICLASS_CLASSES, MULTILABEL_CLASSES
from src.data.cifar100_loader import build_tasks
from src.evaluation.metrics import metric_values
from src.models.cnn_models import SingleConvCNN, MultiConvCNN, FullCNN
from src.models.classical_ml import get_classical_model_specs
from src.models.ensemble_ml import get_ensemble_model_specs

def _synthetic_data():
    class_names = list(FOOD_CONTAINER_CLASSES) + list(MULTILABEL_CLASSES[:2]) + [
        "apple", "bus", "chair", "cloud", "dog", "fish", "rose", "tree"
    ]
    train_targets = np.repeat(np.arange(len(class_names)), 6)
    test_targets = np.repeat(np.arange(len(class_names)), 2)
    rng = np.random.default_rng(42)
    train_images = rng.integers(0, 256, (len(train_targets), 32, 32, 3), dtype=np.uint8)
    test_images = rng.integers(0, 256, (len(test_targets), 32, 32, 3), dtype=np.uint8)
    return train_images, train_targets, test_images, test_targets, class_names

def test_variant4_task_shapes_and_labels():
    train_x, train_y, test_x, test_y, names = _synthetic_data()
    tasks = build_tasks(train_x, train_y, test_x, test_y, names)
    assert set(tasks) == {"binary", "multiclass_cat", "multiclass_onehot", "multilabel"}
    assert tasks["binary"].X_train.shape[0] == 2 * len(FOOD_CONTAINER_CLASSES) * 6
    assert set(np.unique(tasks["binary"].y_train)) == {0, 1}
    cat, onehot = tasks["multiclass_cat"], tasks["multiclass_onehot"]
    assert cat.y_train.ndim == 1
    assert onehot.y_train.shape[1] == len(MULTICLASS_CLASSES)
    assert np.all(onehot.y_train.sum(axis=1) == 1)
    multilabel = tasks["multilabel"]
    assert multilabel.y_train.shape[1] == 6
    assert np.all(multilabel.y_train.sum(axis=1) == 2)
    assert multilabel.X_train.shape[0] == len(MULTILABEL_CLASSES) * 6

def test_cnn_architectures_forward_shapes():
    x = torch.randn(2, 3, 32, 32)
    for model in (SingleConvCNN(3), MultiConvCNN(3), FullCNN(3)):
        assert model(x).shape == (2, 3)

def test_metrics_and_model_catalogues():
    y_true = np.array([[1, 0], [0, 1]])
    y_pred = np.array([[1, 0], [1, 0]])
    accuracy, name, value = metric_values("multilabel", y_true, y_pred)
    assert accuracy == 0.5 and name == "Hamming accuracy"
    assert 0.0 <= value <= 1.0
    assert len(get_classical_model_specs(quick_mode=True)) == 3
    assert len(get_ensemble_model_specs(quick_mode=True)) == 3

if __name__ == "__main__":
    test_variant4_task_shapes_and_labels()
    test_cnn_architectures_forward_shapes()
    test_metrics_and_model_catalogues()
    print("SMOKE TEST PASSED: variant 4 tasks, CNN architectures, metrics and model catalogues.")
