"""Ансамблевые методы: Random Forest, Bagging и Gradient Boosting."""
from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from config import SEED

def get_ensemble_model_specs(quick_mode: bool = False):
    """Возвращает ансамблевые классификаторы и сетки гиперпараметров."""
    if quick_mode:
        return [
            ("RandomForest", RandomForestClassifier(random_state=SEED, n_jobs=1),
             {"n_estimators": [100], "max_depth": [20, None]}),
            ("Bagging", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED),
                                          random_state=SEED, n_jobs=1),
             {"n_estimators": [20], "max_samples": [0.8, 1.0]}),
            ("GradientBoosting (HistGB)", HistGradientBoostingClassifier(random_state=SEED),
             {"max_iter": [80], "max_leaf_nodes": [15, 31], "learning_rate": [0.1]}),
        ]
    return [
        ("RandomForest", RandomForestClassifier(random_state=SEED, n_jobs=1),
         {"n_estimators": [100, 200], "max_depth": [15, 25, None], "min_samples_leaf": [1, 2]}),
        ("Bagging", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED),
                                      random_state=SEED, n_jobs=1),
         {"n_estimators": [30, 50], "max_samples": [0.7, 0.9, 1.0]}),
        ("GradientBoosting (HistGB)", HistGradientBoostingClassifier(random_state=SEED),
         {"max_iter": [100, 160], "max_leaf_nodes": [15, 31], "learning_rate": [0.05, 0.1]}),
    ]
