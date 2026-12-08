"""Настройки лабораторной работы №4, CIFAR-100, вариант 4."""
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
MODELS_DIR = RESULTS_DIR / "saved_models"
VARIANT_NUMBER = 4
SEED = 42
FOOD_CONTAINER_CLASSES = ("bottle", "bowl", "can", "cup", "plate")
MULTICLASS_CLASSES = ("bottle", "bowl", "can")
MULTILABEL_CLASSES = ("turtle", "snail", "bottle")
MULTILABEL_NAMES = ("reptiles", "non-insect invertebrates", "food containers", "turtle", "snail", "bottles")
TASK_NAMES = ("binary", "multiclass_cat", "multiclass_onehot", "multilabel")
PCA_COMPONENTS = 32
HISTOGRAM_BINS = 16
BATCH_SIZE = 64
VALIDATION_BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
QUICK_EPOCHS = 3
DEFAULT_EPOCHS = 15
VALIDATION_SPLIT = 0.15
