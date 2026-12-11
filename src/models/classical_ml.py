"""Одиночные методы машинного обучения и сетки гиперпараметров."""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from config import SEED

def get_classical_model_specs(quick_mode: bool = False):
    """Возвращает KNN, SVM и Decision Tree вместе с сетками GridSearchCV."""
    if quick_mode:
        return [
            ("KNN", KNeighborsClassifier(), {"n_neighbors": [3, 5], "weights": ["distance"]}),
            ("SVM", SVC(), {"C": [1.0, 3.0], "kernel": ["rbf"], "gamma": ["scale"]}),
            ("DecisionTree", DecisionTreeClassifier(random_state=SEED),
             {"max_depth": [12, None], "min_samples_leaf": [1, 3]}),
        ]
    return [
        ("KNN", KNeighborsClassifier(),
         {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"], "p": [1, 2]}),
        ("SVM", SVC(),
         {"C": [0.5, 1.0, 3.0, 5.0], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"]}),
        ("DecisionTree", DecisionTreeClassifier(random_state=SEED),
         {"max_depth": [8, 12, 20, None], "min_samples_leaf": [1, 2, 4],
          "criterion": ["gini", "entropy"]}),
    ]
