"""Run reproducible classical EEG/fNIRS benchmarks and save machine-readable results."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmark import run_classical_benchmark
from src.config import SUBJECTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ma", "mi"], default="ma")
    parser.add_argument("--subjects", nargs="+", default=SUBJECTS,
                        help="Subject IDs, e.g. --subjects 1 2 3. Default: all configured subjects.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-cache", action="store_true", help="Reprocess raw data instead of using cached features.")
    args = parser.parse_args()

    def progress(done: int, total: int, message: str) -> None:
        print(f"[{done}/{total}] {message}", flush=True)

    record = run_classical_benchmark(
        args.subjects,
        task_type=args.task,
        n_splits=args.folds,
        progress_callback=progress,
        use_cache=not args.no_cache,
    )

    print("\n=== Benchmark summary (mean across subjects) ===")
    for model_name, model_summary in record["summary"].items():
        print(f"\n{model_name}")
        for modality, metrics in model_summary.items():
            print(
                f"  {modality:6s} accuracy={metrics['accuracy_mean']:.2f} ± {metrics['accuracy_std']:.2f}% | "
                f"balanced accuracy={metrics['balanced_accuracy_mean']:.2f}% | "
                f"macro-F1={metrics['macro_f1_mean']:.2f}%"
            )
    print(f"\nSaved JSON: {record['artifacts']['json']}")
    print(f"Saved CSV : {record['artifacts']['csv']}")


if __name__ == "__main__":
    main()
