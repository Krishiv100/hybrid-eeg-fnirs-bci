"""Leave-one-session-out evaluation within each participant.

This tests whether models trained on a participant's other sessions transfer to
an unseen session from the same participant. It does NOT test unseen subjects.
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
from src.config import RESULTS_DIR, SUBJECTS
from src.features import extract_eeg_psd_features, extract_fnirs_stat_features
from src.preprocess_eeg import load_and_preprocess_subject_eeg
from src.preprocess_fnirs import load_and_preprocess_subject_fnirs


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred) * 100),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred) * 100),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def run(subjects, task):
    rows = []
    models = ["Shrinkage_LDA", "SVM_RBF", "Random_Forest"]
    for subject in subjects:
        print(f"Loading subject {subject}...", flush=True)
        X_eeg, y_eeg, groups_eeg = load_and_preprocess_subject_eeg(subject, task, return_groups=True)
        X_fnirs, y_fnirs, groups_fnirs = load_and_preprocess_subject_fnirs(subject, task, return_groups=True)
        if not np.array_equal(y_eeg, y_fnirs) or not np.array_equal(groups_eeg, groups_fnirs):
            raise ValueError(f"EEG/fNIRS trial labels or session order do not align for subject {subject}.")
        eeg_features = extract_eeg_psd_features(X_eeg)
        fnirs_features = extract_fnirs_stat_features(X_fnirs)
        session_ids = np.unique(groups_eeg)
        if len(session_ids) < 2:
            raise ValueError(f"Subject {subject} has fewer than two sessions; cannot run session holdout.")

        for heldout in session_ids:
            train_mask = groups_eeg != heldout
            test_mask = groups_eeg == heldout
            y_train, y_test = y_eeg[train_mask], y_eeg[test_mask]
            if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
                raise ValueError(
                    f"Both classes must be represented in train and held-out session. "
                    f"Subject={subject}, heldout={heldout}, train_counts={np.bincount(y_train, minlength=2)}, "
                    f"test_counts={np.bincount(y_test, minlength=2)}"
                )

            X_by_modality = {
                "EEG": eeg_features,
                "fNIRS": fnirs_features,
                "Hybrid": np.concatenate([eeg_features, fnirs_features], axis=1),
            }
            for model_name in models:
                for modality, X in X_by_modality.items():
                    estimator = _make_pipeline(model_name, X.shape[1], 40 if modality != "Hybrid" else 80)
                    estimator.fit(X[train_mask], y_train)
                    pred = estimator.predict(X[test_mask])
                    rows.append(
                        {
                            "subject": subject,
                            "heldout_session": str(heldout),
                            "model": model_name,
                            "modality": modality,
                            "n_train": int(train_mask.sum()),
                            "n_test": int(test_mask.sum()),
                            **metrics(y_test, pred),
                        }
                    )
            print(f"  Held out {heldout}: {int(test_mask.sum())} test trials", flush=True)

    summary = {
        "source": "experiment",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": task,
        "protocol": "leave_one_session_out_within_subject",
        "note": "Tests cross-session transfer within the same subject; not unseen-subject generalisation.",
        "rows": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"session_holdout_{task}.json"
    csv_path = RESULTS_DIR / f"session_holdout_{task}.csv"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["subject", "heldout_session", "model", "modality", "n_train", "n_test", "accuracy", "balanced_accuracy", "macro_f1", "confusion_matrix"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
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
    parser.add_argument("--subjects", nargs="+", default=SUBJECTS[:5])
    args = parser.parse_args()
    run(args.subjects, args.task)


if __name__ == "__main__":
    main()
