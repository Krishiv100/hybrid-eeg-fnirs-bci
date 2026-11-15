"""Fold-safe classical EEG/fNIRS models and genuine out-of-fold stacking."""
from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _classifier(model_name: str):
    if model_name == "Shrinkage_LDA":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if model_name == "SVM_RBF":
        return SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    if model_name == "Random_Forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model '{model_name}'.")


def _make_pipeline(model_name: str, n_features: int, k: int = 40) -> Pipeline:
    selected_k = max(1, min(int(k), int(n_features)))
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("select", SelectKBest(score_func=f_classif, k=selected_k)),
            ("clf", _classifier(model_name)),
        ]
    )


def get_base_models():
    """Compatibility helper returning unfitted model templates.

    Feature selection k is adjusted to the input dimensionality inside the
    evaluation function, so callers should not assume k=40 always applies.
    """
    return {
        name: _make_pipeline(name, 432, 40)
        for name in ("Shrinkage_LDA", "SVM_RBF", "Random_Forest")
    }


def _positive_probability(estimator, X: np.ndarray) -> np.ndarray:
    probabilities = estimator.predict_proba(X)
    classes = list(estimator.named_steps["clf"].classes_)
    if 1 not in classes:
        raise ValueError(f"Classifier was not trained with positive class 1; classes={classes}.")
    return probabilities[:, classes.index(1)]


def _metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred) * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred) * 100.0),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0) * 100.0),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100.0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def _minimum_class_count(y: np.ndarray) -> int:
    _, counts = np.unique(y, return_counts=True)
    return int(counts.min()) if len(counts) else 0


def evaluate_subject_modalities(
    eeg_feats: np.ndarray,
    fnirs_feats: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
    feature_k: int = 40,
):
    """Evaluate EEG, fNIRS, and stacked hybrid models with nested CV.

    The outer StratifiedKFold gives unbiased trial-level out-of-fold predictions.
    For every outer fold, a second CV creates training-only out-of-fold branch
    probabilities; a LogisticRegression meta-classifier learns from those OOF
    probabilities. All scaling and feature selection are fitted inside folds.

    This is still a *within-subject, trial-level* protocol. Use the separate
    LOSO and leave-one-session-out scripts for stronger generalisation claims.
    """
    X_eeg = np.asarray(eeg_feats, dtype=np.float32)
    X_fnirs = np.asarray(fnirs_feats, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64).reshape(-1)

    if X_eeg.ndim != 2 or X_fnirs.ndim != 2:
        raise ValueError("EEG and fNIRS features must both be 2-D matrices.")
    if len(y) != len(X_eeg) or len(y) != len(X_fnirs):
        raise ValueError("EEG features, fNIRS features, and labels have different trial counts.")
    if len(np.unique(y)) != 2 or set(np.unique(y)) != {0, 1}:
        raise ValueError(f"Expected binary labels encoded as 0 and 1; received {np.unique(y).tolist()}.")
    if not (np.isfinite(X_eeg).all() and np.isfinite(X_fnirs).all()):
        raise ValueError("Feature matrices contain NaN or infinite values.")
    if _minimum_class_count(y) < n_splits:
        raise ValueError(
            f"Cannot run {n_splits}-fold stratified CV: smallest class has "
            f"{_minimum_class_count(y)} trials. Reduce n_splits."
        )

    outer_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    model_names = ("Shrinkage_LDA", "SVM_RBF", "Random_Forest")
    all_results: dict[str, dict] = {}

    for model_name in model_names:
        oof_predictions = {"EEG": np.full(len(y), -1, dtype=np.int64),
                           "fNIRS": np.full(len(y), -1, dtype=np.int64),
                           "Hybrid": np.full(len(y), -1, dtype=np.int64)}
        fold_results = []

        for fold_number, (train_idx, test_idx) in enumerate(outer_cv.split(X_eeg, y), start=1):
            y_train = y[train_idx]
            inner_splits = min(3, _minimum_class_count(y_train))
            if inner_splits < 2:
                raise ValueError("Not enough per-class training trials for nested stacking.")
            inner_cv = StratifiedKFold(
                n_splits=inner_splits,
                shuffle=True,
                random_state=random_state + fold_number,
            )

            # Generate leakage-free OOF probabilities on the outer training set.
            meta_train = np.zeros((len(train_idx), 3), dtype=np.float64)
            for inner_train_local, inner_valid_local in inner_cv.split(X_eeg[train_idx], y_train):
                inner_train = train_idx[inner_train_local]
                inner_valid = train_idx[inner_valid_local]

                eeg_model = _make_pipeline(model_name, X_eeg.shape[1], feature_k)
                fnirs_model = _make_pipeline(model_name, X_fnirs.shape[1], feature_k)
                joint = np.concatenate([X_eeg, X_fnirs], axis=1)
                joint_model = _make_pipeline(model_name, joint.shape[1], feature_k * 2)

                eeg_model.fit(X_eeg[inner_train], y[inner_train])
                fnirs_model.fit(X_fnirs[inner_train], y[inner_train])
                joint_model.fit(joint[inner_train], y[inner_train])

                local_rows = inner_valid_local
                meta_train[local_rows, 0] = _positive_probability(eeg_model, X_eeg[inner_valid])
                meta_train[local_rows, 1] = _positive_probability(fnirs_model, X_fnirs[inner_valid])
                meta_train[local_rows, 2] = _positive_probability(joint_model, joint[inner_valid])

            meta_model = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=random_state)
            meta_model.fit(meta_train, y_train)

            # Refit base learners on all outer-training trials, then predict outer test.
            eeg_model = _make_pipeline(model_name, X_eeg.shape[1], feature_k)
            fnirs_model = _make_pipeline(model_name, X_fnirs.shape[1], feature_k)
            joint = np.concatenate([X_eeg, X_fnirs], axis=1)
            joint_model = _make_pipeline(model_name, joint.shape[1], feature_k * 2)
            eeg_model.fit(X_eeg[train_idx], y_train)
            fnirs_model.fit(X_fnirs[train_idx], y_train)
            joint_model.fit(joint[train_idx], y_train)

            meta_test = np.column_stack(
                [
                    _positive_probability(eeg_model, X_eeg[test_idx]),
                    _positive_probability(fnirs_model, X_fnirs[test_idx]),
                    _positive_probability(joint_model, joint[test_idx]),
                ]
            )
            pred_eeg = eeg_model.predict(X_eeg[test_idx]).astype(np.int64)
            pred_fnirs = fnirs_model.predict(X_fnirs[test_idx]).astype(np.int64)
            pred_hybrid = meta_model.predict(meta_test).astype(np.int64)

            oof_predictions["EEG"][test_idx] = pred_eeg
            oof_predictions["fNIRS"][test_idx] = pred_fnirs
            oof_predictions["Hybrid"][test_idx] = pred_hybrid
            fold_results.append(
                {
                    "fold": fold_number,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "EEG": _metric_dict(y[test_idx], pred_eeg),
                    "fNIRS": _metric_dict(y[test_idx], pred_fnirs),
                    "Hybrid": _metric_dict(y[test_idx], pred_hybrid),
                }
            )

        if any(np.any(pred < 0) for pred in oof_predictions.values()):
            raise RuntimeError("Some trials did not receive an out-of-fold prediction.")
        all_results[model_name] = {
            "EEG": _metric_dict(y, oof_predictions["EEG"])["accuracy"],
            "fNIRS": _metric_dict(y, oof_predictions["fNIRS"])["accuracy"],
            "Hybrid": _metric_dict(y, oof_predictions["Hybrid"])["accuracy"],
            "metrics": {
                modality: _metric_dict(y, predictions)
                for modality, predictions in oof_predictions.items()
            },
            "folds": fold_results,
        }

    return all_results
