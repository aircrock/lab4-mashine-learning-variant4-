"""Формирование CSV, Markdown и PDF отчётов по экспериментам."""
import json
from pathlib import Path
from typing import Any
import matplotlib
import pandas as pd
from config import SEED, VARIANT_NUMBER
from src.data.cifar100_loader import TaskData
from src.training.ml_trainer import RunResult

def interpretation(model: str) -> str:
    if "Full_Pool_BN" in model:
        return ("Сеть сочетает свёртки, Batch Normalization, pooling и Dropout: "
                "извлекает иерархические признаки и ограничивает переобучение.")
    if "MultiConv" in model:
        return ("Несколько свёрточных слоёв позволяют выделять признаки разных уровней, "
                "но отсутствие pooling/нормализации может ухудшать обобщение.")
    if "SingleConv" in model:
        return ("Один свёрточный слой извлекает преимущественно простые локальные признаки; "
                "выразительность модели ограничена.")
    if model == "SVM":
        return ("SVM строит нелинейную границу в пространстве PCA и цветовых гистограмм; "
                "качество зависит от выбранного ядра и параметра регуляризации.")
    if model == "KNN":
        return ("KNN опирается на расстояния между векторами признаков и чувствителен "
                "к шуму и потере пространственной структуры при векторизации.")
    if model == "DecisionTree":
        return ("Одиночное дерево может переобучаться и формирует последовательность "
                "осевых разбиений, ограниченно описывающих визуальные признаки.")
    if model == "RandomForest":
        return ("Случайный лес усредняет множество деревьев и снижает дисперсию, "
                "однако зависит от информативности подготовленных признаков.")
    if model == "Bagging":
        return ("Бэггинг уменьшает нестабильность базовых деревьев за счёт обучения "
                "на разных bootstrap-подвыборках.")
    return ("Градиентный бустинг последовательно исправляет ошибки предыдущих деревьев "
            "и моделирует нелинейные зависимости в признаках.")

def write_reports(tasks: dict[str, TaskData], all_results: dict[str, list[RunResult]],
                  results_dir: Path, epochs: int, device: str) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for task_name, results in all_results.items():
        for r in results:
            rows.append({
                "task": task_name, "model_group": r.group, "model": r.model,
                "test_accuracy": r.accuracy, "secondary_metric": r.secondary_name,
                "secondary_value": r.secondary_value, "train_seconds": r.train_seconds,
                "cnn_trainable_parameters": r.num_params if r.group == "CNN" else "",
                "best_parameters": json.dumps(r.best_params, ensure_ascii=False, default=str)
            })
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "summary_metrics.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Отчёт по лабораторной работе: классификация изображений CIFAR-100",
        "",
        "**Вариант 4.**",
        "",
        "## 1. Цель работы",
        "Сравнить одиночные методы машинного обучения, ансамблевые алгоритмы и свёрточные "
        "нейронные сети для классификации изображений CIFAR-100.",
        "",
        "## 2. Постановка задач варианта 4",
        "- **Бинарная классификация:** суперкласс food containers (bottles, bowls, cans, cups, plates) "
        "против остальных 95 классов.",
        "- **Многоклассовая классификация:** bottles, bowls, cans; реализованы категориальные и one-hot метки.",
        "- **Многометочная классификация:** одновременное определение суперкласса и точного класса: "
        "turtle → reptiles, snail → non-insect invertebrates, bottles → food containers. "
        "Целевой вектор содержит 6 бинарных признаков; у каждого целевого изображения активны две метки.",
        "",
        "## 3. Данные и предварительная обработка",
        "Используется официальный CIFAR-100: 50 000 обучающих и 10 000 тестовых цветных изображений "
        "размера 32×32. Для классических ML-моделей пиксели масштабируются, сжимаются PCA до 32 компонент, "
        "после чего объединяются с RGB-гистограммами (16 bins на канал). Преобразования обучаются только "
        "на тренировочной части. CNN получают изображения напрямую после нормализации.",
        "",
        "Для бинарной задачи обучающая выборка сбалансирована: все 2 500 положительных примеров "
        "суперкласса food containers и 2 500 случайных отрицательных примеров. Тестирование выполняется "
        "на исходной полной тестовой выборке CIFAR-100. Для двух многоклассовых задач и multilabel "
        "используются все доступные изображения выбранных классов: 1 500 train и 300 test.",
        "",
        "## 4. Методы",
        "Одиночные методы: KNN, SVM, Decision Tree. Ансамбли: Random Forest, Bagging, "
        "HistGradientBoostingClassifier (градиентный бустинг). Для классических моделей выполняется "
        "GridSearchCV. CNN: одиночная свёртка; несколько свёрточных слоёв; свёрточные блоки с BatchNorm, "
        "MaxPooling и Dropout. Нейросети обучаются оптимизатором AdamW; для бинарной и многометочной "
        "задач и one-hot используется BCEWithLogitsLoss, для категориальной — CrossEntropyLoss.",
        "",
        f"Параметры запуска: {epochs} эпох CNN, устройство {device}, random seed = {SEED}.",
        "",
        "## 5. Результаты",
        "",
        "| Задача | Метод | Test Accuracy | Доп. метрика | Значение | Время, с |",
        "|---|---|---:|---|---:|---:|"
    ]
    for r in rows:
        lines.append(f"| {r['task']} | {r['model']} | {r['test_accuracy']:.4f} | "
                     f"{r['secondary_metric']} | {r['secondary_value']:.4f} | {r['train_seconds']:.1f} |")

    lines += ["", "## 6. Сравнение CNN", ""]
    for task_name, results in all_results.items():
        cnn = [r for r in results if r.group == "CNN"]
        if cnn:
            lines += [f"### {task_name}", "", "| Архитектура | Параметры | Test Accuracy |",
                      "|---|---:|---:|"]
            for r in cnn:
                lines.append(f"| {r.model} | {r.num_params:,} | {r.accuracy:.4f} |")
            lines.append("")

    lines += ["## 7. Наилучшие и наихудшие методы", ""]
    for task_name, results in all_results.items():
        ordered = sorted(results, key=lambda r: r.accuracy)
        if not ordered:
            continue
        worst, best = ordered[0], ordered[-1]
        lines += [
            f"### {tasks[task_name].title}",
            f"- **Лучший метод:** {best.model}, Test Accuracy = {best.accuracy:.4f}. "
            f"{interpretation(best.model)}",
            f"- **Худший метод:** {worst.model}, Test Accuracy = {worst.accuracy:.4f}. "
            f"{interpretation(worst.model)}",
            f"- Матрицы ошибок, диаграмма сравнения и кривые обучения находятся в каталоге plots/{task_name}/.",
            ""
        ]

    lines += [
        "## 8. Вывод",
        "Качество методов сравнивается по Test Accuracy; для бинарной задачи дополнительно "
        "приведён F1 положительного класса, для многоклассовых — Macro F1, для multilabel — "
        "Hamming accuracy. Accuracy multilabel является subset accuracy: пример считается "
        "верно классифицированным, только если правильно предсказаны все шесть меток. "
        "При интерпретации бинарной задачи следует учитывать, что тестовая выборка сохраняет "
        "естественный дисбаланс CIFAR-100, тогда как обучение сбалансировано.",
        "",
        "Результаты получены запуском конвейера на CIFAR-100; случайные состояния фиксированы."
    ]
    (results_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # PDF-версия отчёта с русским шрифтом и графиками.
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
        from xml.sax.saxutils import escape

        font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        pdfmetrics.registerFont(TTFont("DejaVu", str(font_path)))
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(name="RuTitle", parent=styles["Title"], fontName="DejaVu",
                                  fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=12))
        styles.add(ParagraphStyle(name="RuH1", parent=styles["Heading1"], fontName="DejaVu",
                                  fontSize=13, leading=16, spaceBefore=10, spaceAfter=6))
        styles.add(ParagraphStyle(name="RuBody", parent=styles["BodyText"], fontName="DejaVu",
                                  fontSize=8.5, leading=12, spaceAfter=5))
        story = [
            Paragraph("Отчёт по лабораторной работе<br/>Классификация изображений CIFAR-100", styles["RuTitle"]),
            Paragraph("Вариант 4", styles["RuH1"]),
            Paragraph("Цель работы — сравнить одиночные и ансамблевые методы ML, а также три архитектуры CNN.", styles["RuBody"]),
            Paragraph("Постановка задач", styles["RuH1"]),
            Paragraph("Бинарная: food containers против остальных классов. Многоклассовая: bottles, bowls, cans "
                      "(категориальные и one-hot метки). Многометочная: turtle/reptiles, snail/non-insect "
                      "invertebrates, bottles/food containers; целевой вектор содержит шесть признаков.", styles["RuBody"]),
            Paragraph("Данные и методы", styles["RuH1"]),
            Paragraph("CIFAR-100 содержит 50 000 обучающих и 10 000 тестовых изображений 32×32. Для ML "
                      "использованы StandardScaler, PCA (32 компоненты) и RGB-гистограммы. Гиперпараметры "
                      "подбираются GridSearchCV. CNN обучаются AdamW; число эпох: " + str(epochs) +
                      "; устройство: " + escape(device) + ".", styles["RuBody"]),
            Paragraph("Результаты", styles["RuH1"])
        ]
        for task_name, results in all_results.items():
            story.append(Paragraph(escape(tasks[task_name].title), styles["RuH1"]))
            data = [["Метод", "Accuracy", "Доп. метрика", "Значение", "Время, с"]]
            for r in results:
                data.append([r.model, f"{r.accuracy:.4f}", r.secondary_name,
                             f"{r.secondary_value:.4f}", f"{r.train_seconds:.1f}"])
            table = Table(data, repeatRows=1, colWidths=[48*mm, 20*mm, 34*mm, 20*mm, 20*mm])
            table.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), "DejaVu"),
                ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f1")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
            ]))
            story += [table, Spacer(1, 5*mm)]
            best = max(results, key=lambda r: r.accuracy)
            worst = min(results, key=lambda r: r.accuracy)
            story.append(Paragraph(
                f"Лучший метод: {escape(best.model)} ({best.accuracy:.4f}). "
                f"Худший метод: {escape(worst.model)} ({worst.accuracy:.4f}).",
                styles["RuBody"]))
            chart = results_dir / "plots" / task_name / "accuracy_comparison.png"
            if chart.exists():
                story.append(Image(str(chart), width=165*mm, height=94*mm))
            curves = results_dir / "plots" / task_name / "cnn_learning_curves.png"
            if curves.exists():
                story.append(Image(str(curves), width=165*mm, height=64*mm))
        story += [
            PageBreak(),
            Paragraph("Выводы", styles["RuH1"]),
            Paragraph("Наилучший и наихудший методы определяются отдельно для каждой постановки "
                      "по тестовой Accuracy. Для бинарной задачи дополнительно анализируется F1 "
                      "положительного класса, для многоклассовых — Macro F1, для multilabel — "
                      "Hamming accuracy и точное совпадение полного вектора меток (subset accuracy). "
                      "Матрицы ошибок всех моделей сохранены в каталоге plots каждого эксперимента.",
                      styles["RuBody"])
        ]
        pdf = SimpleDocTemplate(str(results_dir / "report.pdf"), pagesize=A4,
                                rightMargin=15*mm, leftMargin=15*mm, topMargin=15*mm, bottomMargin=15*mm)
        pdf.build(story)
    except Exception as exc:
        print(f"Предупреждение: PDF не создан ({exc}); Markdown-отчёт сохранён.", flush=True)
