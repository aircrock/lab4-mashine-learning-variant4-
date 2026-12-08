# Отчёт по лабораторной работе: классификация изображений CIFAR-100

**Вариант 4.**

## 1. Цель работы
Сравнить одиночные методы машинного обучения, ансамблевые алгоритмы и свёрточные нейронные сети для классификации изображений CIFAR-100.

## 2. Постановка задач варианта 4
- **Бинарная классификация:** суперкласс food containers (bottles, bowls, cans, cups, plates) против остальных 95 классов.
- **Многоклассовая классификация:** bottles, bowls, cans; реализованы категориальные и one-hot метки.
- **Многометочная классификация:** одновременное определение суперкласса и точного класса: turtle → reptiles, snail → non-insect invertebrates, bottles → food containers. Целевой вектор содержит 6 бинарных признаков; у каждого целевого изображения активны две метки.

## 3. Данные и предварительная обработка
Используется официальный CIFAR-100: 50 000 обучающих и 10 000 тестовых цветных изображений размера 32×32. Для классических ML-моделей пиксели масштабируются, сжимаются PCA до 32 компонент, после чего объединяются с RGB-гистограммами (16 bins на канал). Преобразования обучаются только на тренировочной части. CNN получают изображения напрямую после нормализации.

Для бинарной задачи обучающая выборка сбалансирована: все 2 500 положительных примеров суперкласса food containers и 2 500 случайных отрицательных примеров. Тестирование выполняется на исходной полной тестовой выборке CIFAR-100. Для двух многоклассовых задач и multilabel используются все доступные изображения выбранных классов: 1 500 train и 300 test.

## 4. Методы
Одиночные методы: KNN, SVM, Decision Tree. Ансамбли: Random Forest, Bagging, HistGradientBoostingClassifier (градиентный бустинг). Для классических моделей выполняется GridSearchCV. CNN: одиночная свёртка; несколько свёрточных слоёв; свёрточные блоки с BatchNorm, MaxPooling и Dropout. Нейросети обучаются оптимизатором AdamW; для бинарной и многометочной задач и one-hot используется BCEWithLogitsLoss, для категориальной — CrossEntropyLoss.

Параметры запуска: 3 эпох CNN, устройство cpu, random seed = 42.

## 5. Результаты

| Задача | Метод | Test Accuracy | Доп. метрика | Значение | Время, с |
|---|---|---:|---|---:|---:|
| binary | KNN | 0.7368 | F1 positive | 0.2167 | 2.9 |
| binary | SVM | 0.7839 | F1 positive | 0.2489 | 3.6 |
| binary | DecisionTree | 0.6899 | F1 positive | 0.1553 | 1.1 |
| binary | RandomForest | 0.7529 | F1 positive | 0.2093 | 4.6 |
| binary | Bagging | 0.7575 | F1 positive | 0.2114 | 8.4 |
| binary | GradientBoosting (HistGB) | 0.7667 | F1 positive | 0.2343 | 1.6 |
| binary | CNN_SingleConv | 0.7923 | F1 positive | 0.2033 | 0.7 |
| binary | CNN_MultiConv | 0.8588 | F1 positive | 0.2699 | 2.3 |
| binary | CNN_Full_Pool_BN | 0.4509 | F1 positive | 0.1414 | 17.6 |
| multiclass_cat | KNN | 0.6233 | Macro F1 | 0.6238 | 0.1 |
| multiclass_cat | SVM | 0.7067 | Macro F1 | 0.7061 | 0.2 |
| multiclass_cat | DecisionTree | 0.4200 | Macro F1 | 0.4196 | 0.2 |
| multiclass_cat | RandomForest | 0.6567 | Macro F1 | 0.6557 | 1.3 |
| multiclass_cat | Bagging | 0.5633 | Macro F1 | 0.5617 | 1.4 |
| multiclass_cat | GradientBoosting (HistGB) | 0.6833 | Macro F1 | 0.6835 | 2.4 |
| multiclass_cat | CNN_SingleConv | 0.5000 | Macro F1 | 0.4972 | 0.2 |
| multiclass_cat | CNN_MultiConv | 0.5800 | Macro F1 | 0.5668 | 0.6 |
| multiclass_cat | CNN_Full_Pool_BN | 0.6033 | Macro F1 | 0.5751 | 3.4 |
| multiclass_onehot | KNN | 0.6233 | Macro F1 | 0.6238 | 0.2 |
| multiclass_onehot | SVM | 0.7067 | Macro F1 | 0.7052 | 0.4 |
| multiclass_onehot | DecisionTree | 0.5100 | Macro F1 | 0.4888 | 0.7 |
| multiclass_onehot | RandomForest | 0.6433 | Macro F1 | 0.6413 | 3.9 |
| multiclass_onehot | Bagging | 0.5933 | Macro F1 | 0.5915 | 6.0 |
| multiclass_onehot | GradientBoosting (HistGB) | 0.6633 | Macro F1 | 0.6625 | 2.4 |
| multiclass_onehot | CNN_SingleConv | 0.4100 | Macro F1 | 0.3538 | 0.2 |
| multiclass_onehot | CNN_MultiConv | 0.4067 | Macro F1 | 0.3457 | 0.8 |
| multiclass_onehot | CNN_Full_Pool_BN | 0.6467 | Macro F1 | 0.6433 | 3.4 |
| multilabel | KNN | 0.6567 | Hamming accuracy | 0.8067 | 0.2 |
| multilabel | SVM | 0.6733 | Hamming accuracy | 0.8544 | 0.7 |
| multilabel | DecisionTree | 0.3300 | Hamming accuracy | 0.6900 | 1.5 |
| multilabel | RandomForest | 0.5067 | Hamming accuracy | 0.8111 | 7.4 |
| multilabel | Bagging | 0.4633 | Hamming accuracy | 0.7778 | 10.8 |
| multilabel | GradientBoosting (HistGB) | 0.6133 | Hamming accuracy | 0.8322 | 5.4 |
| multilabel | CNN_SingleConv | 0.4167 | Hamming accuracy | 0.7439 | 0.2 |
| multilabel | CNN_MultiConv | 0.4167 | Hamming accuracy | 0.7489 | 0.6 |
| multilabel | CNN_Full_Pool_BN | 0.5600 | Hamming accuracy | 0.7878 | 3.3 |

## 6. Сравнение CNN

### binary

| Архитектура | Параметры | Test Accuracy |
|---|---:|---:|
| CNN_SingleConv | 16,961 | 0.7923 |
| CNN_MultiConv | 159,041 | 0.8588 |
| CNN_Full_Pool_BN | 111,329 | 0.4509 |

### multiclass_cat

| Архитектура | Параметры | Test Accuracy |
|---|---:|---:|
| CNN_SingleConv | 17,091 | 0.5000 |
| CNN_MultiConv | 159,299 | 0.5800 |
| CNN_Full_Pool_BN | 111,459 | 0.6033 |

### multiclass_onehot

| Архитектура | Параметры | Test Accuracy |
|---|---:|---:|
| CNN_SingleConv | 17,091 | 0.4100 |
| CNN_MultiConv | 159,299 | 0.4067 |
| CNN_Full_Pool_BN | 111,459 | 0.6467 |

### multilabel

| Архитектура | Параметры | Test Accuracy |
|---|---:|---:|
| CNN_SingleConv | 17,286 | 0.4167 |
| CNN_MultiConv | 159,686 | 0.4167 |
| CNN_Full_Pool_BN | 111,654 | 0.5600 |

## 7. Наилучшие и наихудшие методы

### Бинарная классификация: food containers против остальных
- **Лучший метод:** CNN_MultiConv, Test Accuracy = 0.8588. Несколько свёрточных слоёв позволяют выделять признаки разных уровней, но отсутствие pooling/нормализации может ухудшать обобщение.
- **Худший метод:** CNN_Full_Pool_BN, Test Accuracy = 0.4509. Сеть сочетает свёртки, Batch Normalization, pooling и Dropout: извлекает иерархические признаки и ограничивает переобучение.
- Матрицы ошибок, диаграмма сравнения и кривые обучения находятся в каталоге plots/binary/.

### Многоклассовая классификация: категориальные метки
- **Лучший метод:** SVM, Test Accuracy = 0.7067. SVM строит нелинейную границу в пространстве PCA и цветовых гистограмм; качество зависит от выбранного ядра и параметра регуляризации.
- **Худший метод:** DecisionTree, Test Accuracy = 0.4200. Одиночное дерево может переобучаться и формирует последовательность осевых разбиений, ограниченно описывающих визуальные признаки.
- Матрицы ошибок, диаграмма сравнения и кривые обучения находятся в каталоге plots/multiclass_cat/.

### Многоклассовая классификация: one-hot кодирование
- **Лучший метод:** SVM, Test Accuracy = 0.7067. SVM строит нелинейную границу в пространстве PCA и цветовых гистограмм; качество зависит от выбранного ядра и параметра регуляризации.
- **Худший метод:** CNN_MultiConv, Test Accuracy = 0.4067. Несколько свёрточных слоёв позволяют выделять признаки разных уровней, но отсутствие pooling/нормализации может ухудшать обобщение.
- Матрицы ошибок, диаграмма сравнения и кривые обучения находятся в каталоге plots/multiclass_onehot/.

### Многометочная классификация: суперкласс и точный класс
- **Лучший метод:** SVM, Test Accuracy = 0.6733. SVM строит нелинейную границу в пространстве PCA и цветовых гистограмм; качество зависит от выбранного ядра и параметра регуляризации.
- **Худший метод:** DecisionTree, Test Accuracy = 0.3300. Одиночное дерево может переобучаться и формирует последовательность осевых разбиений, ограниченно описывающих визуальные признаки.
- Матрицы ошибок, диаграмма сравнения и кривые обучения находятся в каталоге plots/multilabel/.

## 8. Вывод
Качество методов сравнивается по Test Accuracy; для бинарной задачи дополнительно приведён F1 положительного класса, для многоклассовых — Macro F1, для multilabel — Hamming accuracy. Accuracy multilabel является subset accuracy: пример считается верно классифицированным, только если правильно предсказаны все шесть меток. При интерпретации бинарной задачи следует учитывать, что тестовая выборка сохраняет естественный дисбаланс CIFAR-100, тогда как обучение сбалансировано.

Результаты получены запуском конвейера на CIFAR-100; случайные состояния фиксированы.