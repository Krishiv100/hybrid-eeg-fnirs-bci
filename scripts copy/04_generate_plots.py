"""Generate plots from saved experiment result JSON (never from hardcoded scores)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, RESULTS_DIR
from src.preprocess_fnirs import load_and_preprocess_subject_fnirs


def plot_saved_benchmark(task: str, model_name: str) -> Path:
    result_path = RESULTS_DIR / f"classical_{task}.json"
    if not result_path.exists():
        raise FileNotFoundError(
            f"No saved benchmark found at {result_path}. Run scripts/02_train_classical.py first."
        )
    record = json.loads(result_path.read_text(encoding="utf-8"))
    if record.get("source") != "experiment":
        raise ValueError("Result file is not marked as a real experiment.")
    if model_name not in record.get("summary", {}):
        raise KeyError(f"Model {model_name} not found in {result_path}.")

    modalities = ["EEG", "fNIRS", "Hybrid"]
    means = [record["summary"][model_name][name]["accuracy_mean"] for name in modalities]
    errors = [record["summary"][model_name][name]["accuracy_std"] for name in modalities]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=180)
    bars = ax.bar(modalities, means, yerr=errors, capsize=5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"{model_name}: {record.get('task_label', task)}")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", fontsize=9)
    fig.text(
        0.5,
        0.01,
        f"Source: saved experiment | subjects={record['dataset']['n_subjects']} | "
        f"protocol={record['protocol']['name']}",
        ha="center",
        fontsize=7,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    output = FIGURES_DIR / f"{model_name.lower()}_{task}_performance.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_fnirs_response(subject: str, task: str) -> Path:
    X_fnirs, y = load_and_preprocess_subject_fnirs(subject, task)
    active = X_fnirs[y == 0]
    if len(active) == 0:
        raise ValueError(f"No class-0 active trials for subject {subject}.")
    fs = 10.0
    time_axis = np.arange(X_fnirs.shape[-1]) / fs
    hbo = active[:, 0, :].mean(axis=0)
    hbr = active[:, 36, :].mean(axis=0)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=180)
    ax.plot(time_axis, hbo, label="HbO, channel 1", linewidth=2)
    ax.plot(time_axis, hbr, label="HbR, channel 1", linewidth=2, linestyle="--")
    ax.axvline(0, color="gray", linestyle=":", label="Task onset")
    ax.set_xlabel("Time after task onset (s)")
    ax.set_ylabel("Relative concentration change (MBLL output)")
    ax.set_title(f"Mean task-evoked fNIRS response — subject {subject}")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    output = FIGURES_DIR / f"fnirs_response_sub-{int(subject):02d}_{task}.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ma", "mi"], default="ma")
    parser.add_argument("--model", choices=["Shrinkage_LDA", "SVM_RBF", "Random_Forest"], default="Shrinkage_LDA")
    parser.add_argument("--subject", default="1", help="Subject for the fNIRS response curve.")
    args = parser.parse_args()
    print("Saved:", plot_saved_benchmark(args.task, args.model))
    print("Saved:", plot_fnirs_response(args.subject, args.task))


if __name__ == "__main__":
    main()
