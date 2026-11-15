"""Leave-one-subject-out evaluation for participant-independent generalisation.

This is stricter than the original per-subject random-fold protocol. Feature
scaling and selection are fitted using training participants only. A low score
is still a meaningful result and should be reported rather than hidden.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classical_ml import _make_pipeline
from src.config import FEATURES_DIR, RESULTS_DIR, SUBJECTS
from src.features import extract_eeg_psd_features, extract_fnirs_stat_features
from src.preprocess_eeg import load_and_preprocess_subject_eeg
from src.preprocess_fnirs import load_and_preprocess_subject_fnirs


def load_subject_features(subject: str, task: str):
    cache = FEATURES_DIR / f"sub-{int(subject):02d}_{task}_features.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            needed = {"eeg_feats", "fnirs_feats", "y", "groups"}
            if needed.issubset(data.files):
                return data["eeg_feats"], data["fnirs_feats"], data["y"]

    X_eeg, y_eeg, groups_eeg = load_and_preprocess_subject_eeg(subject, task, return_groups=True)
    X_fnirs, y_fnirs, groups_fnirs = load_and_preprocess_subject_fnirs(subject, task, return_groups=True)
    if not np.array_equal(y_eeg, y_fnirs) or not np.array_equal(groups_eeg, groups_fnirs):
        raise ValueError(f"EEG/fNIRS labels do not align for subject {subject}.")
    eeg = extract_eeg_psd_features(X_eeg)
    fnirs = extract_fnirs_stat_features(X_fnirs)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, eeg_feats=eeg, fnirs_feats=fnirs, y=y_eeg, groups=groups_eeg)
    return eeg, fnirs, y_eeg


def _metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred) * 100),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred) * 100),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def run(subjects: list[str], task: str):
    if len(subjects) < 2:
        raise ValueError("LOSO requires at least two subjects.")
    data = {}
    for subject in subjects:
        print(f"Preparing subject {subject}...", flush=True)
        data[subject] = load_subject_features(subject, task)

    model_names = ["Shrinkage_LDA", "SVM_RBF", "Random_Forest"]
    rows = []
    for heldout in subjects:
        train_subjects = [s for s in subjects if s != heldout]
        X_eeg_train = np.concatenate([data[s][0] for s in train_subjects], axis=0)
        X_fnirs_train = np.concatenate([data[s][1] for s in train_subjects], axis=0)
        y_train = np.concatenate([data[s][2] for s in train_subjects], axis=0)
        X_eeg_test, X_fnirs_test, y_test = data[heldout]

        if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
            raise ValueError(f"Both classes must be represented in train and test for held-out subject {heldout}.")
        matrices = {
            "EEG": (X_eeg_train, X_eeg_test),
            "fNIRS": (X_fnirs_train, X_fnirs_test),
            "Hybrid": (
                np.concatenate([X_eeg_train, X_fnirs_train], axis=1),
                np.concatenate([X_eeg_test, X_fnirs_test], axis=1),
            ),
        }
        for model_name in model_names:
            for modality, (X_train, X_test) in matrices.items():
                k = 80 if modality == "Hybrid" else 40
                estimator = _make_pipeline(model_name, X_train.shape[1], k)
                estimator.fit(X_train, y_train)
                prediction = estimator.predict(X_test)
                rows.append(
                    {
                        "heldout_subject": heldout,
                        "n_train_subjects": len(train_subjects),
                        "n_train_trials": int(len(y_train)),
                        "n_test_trials": int(len(y_test)),
                        "model": model_name,
                        "modality": modality,
                        **_metrics(y_test, prediction),
                    }
                )
        print(f"Held out subject {heldout}: evaluated", flush=True)

    record = {
        "source": "experiment",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": task,
        "protocol": "leave_one_subject_out",
        "subjects": subjects,
        "rows": rows,
        "note": "Each test participant is excluded entirely from preprocessing-based model fitting, scaling, and feature selection. No hyperparameter search is performed using held-out labels.",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"loso_{task}.json"
    csv_path = RESULTS_DIR / f"loso_{task}.csv"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["heldout_subject", "n_train_subjects", "n_train_trials", "n_test_trials", "model", "modality", "accuracy", "balanced_accuracy", "macro_f1", "confusion_matrix"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            serialised = dict(row)
            serialised["confusion_matrix"] = json.dumps(serialised["confusion_matrix"])
            writer.writerow(serialised)
    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ma", "mi"], default="ma")
    parser.add_argument("--subjects", nargs="+", default=SUBJECTS)
    args = parser.parse_args()
    run(args.subjects, args.task)


if __name__ == "__main__":
    main()
