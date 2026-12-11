"""Загрузка CIFAR-100 и формирование задач варианта 4."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from torchvision.datasets import CIFAR100
from config import FOOD_CONTAINER_CLASSES, MULTICLASS_CLASSES, MULTILABEL_CLASSES, MULTILABEL_NAMES, SEED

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
        ["bottles", "bowls", "cans"],
        "Обучение: 500 изображений каждого из трёх классов (1500 всего); "
        "тест: 100 изображений каждого класса (300 всего)."
    )
    tasks["multiclass_onehot"] = TaskData(
        "multiclass_onehot", "Многоклассовая классификация: one-hot кодирование",
        train_images[train_mask], test_images[test_mask],
        np.eye(3, dtype=np.int64)[y_cat_train], np.eye(3, dtype=np.int64)[y_cat_test],
        ["bottles", "bowls", "cans"],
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
            class_to_id["bottle"]: (2, 5),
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


def load_tasks(data_dir: str | Path = "data") -> dict[str, TaskData]:
    """Скачивает CIFAR-100 и возвращает задачи варианта 4."""
    train_set = CIFAR100(root=str(data_dir), train=True, download=True)
    test_set = CIFAR100(root=str(data_dir), train=False, download=True)
    return build_tasks(
        np.asarray(train_set.data), np.asarray(train_set.targets, dtype=np.int64),
        np.asarray(test_set.data), np.asarray(test_set.targets, dtype=np.int64),
        train_set.classes,
    )
