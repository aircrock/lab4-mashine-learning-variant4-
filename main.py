"""Точка входа лабораторной работы №4: CIFAR-100, вариант 4."""
import argparse
from pathlib import Path
from config import DATA_DIR, DEFAULT_EPOCHS, QUICK_EPOCHS, RESULTS_DIR, TASK_NAMES, SEED
from src.data.cifar100_loader import load_tasks
from src.data.preprocessing import extract_ml_features
from src.evaluation.report_generator import write_reports
from src.evaluation.visualization import create_task_plots
from src.training.cnn_trainer import train_cnn
from src.training.ml_trainer import train_classical
from src.utils.seed import get_device, set_seed

def run_pipeline(data_dir: str | Path = DATA_DIR, output_dir: str | Path = RESULTS_DIR,
                 selected_tasks: list[str] | None = None, quick: bool = False,
                 epochs_override: int | None = None, device_str: str = "auto") -> Path:
    """Запускает выбранные задачи и сохраняет метрики, графики и отчёты."""
    set_seed(SEED)
    device = get_device(device_str)
    epochs = epochs_override if epochs_override is not None else (QUICK_EPOCHS if quick else DEFAULT_EPOCHS)
    tasks = load_tasks(data_dir)
    selected = selected_tasks or list(TASK_NAMES)
    unknown = set(selected) - set(tasks)
    if unknown:
        raise ValueError(f"Неизвестные задачи: {sorted(unknown)}")
    tasks = {name: tasks[name] for name in selected}
    output_dir = Path(output_dir)
    all_results = {}
    for task_name, task in tasks.items():
        print(f"\n=== {task.title} ===", flush=True)
        print(task.train_description, flush=True)
        X_train_feat, X_test_feat = extract_ml_features(task.X_train, task.X_test)
        classical_results = train_classical(task, X_train_feat, X_test_feat, quick)
        cnn_results = train_cnn(task, epochs, device)
        results = classical_results + cnn_results
        all_results[task_name] = results
        create_task_plots(task, results, output_dir / "plots")
    write_reports(tasks, all_results, output_dir, epochs, str(device))
    report_path = output_dir / "report.md"
    print(f"\nГотово. Отчёты: {report_path} и {output_dir / 'report.pdf'}", flush=True)
    print(f"Сводная таблица: {output_dir / 'summary_metrics.csv'}", flush=True)
    return report_path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Лабораторная работа №4: CIFAR-100, вариант 4")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--quick", action="store_true", help="Сокращённая сетка гиперпараметров и 2-fold CV")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Количество эпох CNN (по умолчанию 3 в quick и 15 в полном режиме)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--tasks", nargs="+", choices=list(TASK_NAMES), default=list(TASK_NAMES))
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    run_pipeline(data_dir=args.data_dir, output_dir=args.output_dir, selected_tasks=args.tasks,
                 quick=args.quick, epochs_override=args.epochs, device_str=args.device)

if __name__ == "__main__":
    main()
