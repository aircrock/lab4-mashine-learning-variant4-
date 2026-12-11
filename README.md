# Лабораторная работа №4 — CIFAR-100, вариант 4

Модульный проект для сравнения классических методов машинного обучения, ансамблевых алгоритмов и трёх свёрточных нейронных сетей на CIFAR-100. Организация проекта повторяет пример варианта 12, а классы и разметка соответствуют варианту 4.

## Постановка задач

1. **Бинарная классификация:** суперкласс food containers — bottle, bowl, can, cup, plate — против остальных 95 классов.
2. **Многоклассовая классификация:** bottles, bowls, cans с категориальными метками.
3. **One-Hot классификация:** те же три класса с one-hot кодированием.
4. **Многометочная классификация:** одновременно определяется суперкласс и точный класс: turtle → reptiles, snail → non-insect invertebrates, bottle → food containers. Целевой вектор содержит 6 признаков; у каждого примера активны две метки.

## Методы

- Одиночные ML: KNN, SVM, Decision Tree.
- Ансамбли: Random Forest, Bagging, Gradient Boosting (HistGradientBoostingClassifier).
- Три CNN на PyTorch: CNN_SingleConv, CNN_MultiConv, CNN_Full_Pool_BN.
- Подбор гиперпараметров классических и ансамблевых моделей через GridSearchCV.

## Структура проекта

~~~text
lab4-mashine-learning-variant4-/
├── main.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
├── .github/workflows/experiment.yml
├── src/
│   ├── data/
│   │   ├── cifar100_loader.py
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── classical_ml.py
│   │   ├── ensemble_ml.py
│   │   └── cnn_models.py
│   ├── training/
│   │   ├── ml_trainer.py
│   │   └── cnn_trainer.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── visualization.py
│   │   └── results_export.py       # Экспорт метрик в CSV
│   └── utils/seed.py
├── tests/test_pipeline.py
└── results/
    ├── summary_metrics.csv
    └── plots/{binary,multiclass_cat,multiclass_onehot,multilabel}/
~~~

## Установка и запуск

Требуется Python 3.10 или новее.

~~~bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
~~~

Полный запуск всех задач: python main.py

Быстрый запуск: python main.py --quick

Отдельные задачи: python main.py --quick --tasks binary multilabel

Число эпох и устройство: python main.py --epochs 15 --device cpu

Первый запуск скачивает CIFAR-100 в data/. Датасет исключён из Git.

## Проверка

~~~bash
python -m tests.test_pipeline
~~~

Smoke-тесты используют синтетические данные и проверяют построение задач, one-hot/multilabel разметку, выходы CNN и каталог моделей без скачивания датасета.

## Результаты

В results/ хранятся summary_metrics.csv и графики по каждой задаче: матрицы ошибок, сравнение Accuracy, кривые обучения CNN и число обучаемых параметров. PDF-отчёт подготавливается отдельно и программой не генерируется.

Для бинарной задачи обучение сбалансировано случайной выборкой отрицательных примеров, а тестирование проводится на полной тестовой части CIFAR-100. Для multilabel Test Accuracy является subset accuracy: весь вектор меток должен совпасть; дополнительно приводится Hamming Accuracy. Все случайные состояния фиксируются значением 42.
