"""Dual-branch EEG/fNIRS network with validation-based early stopping."""
from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler


class EEGBranchNet(nn.Module):
    """Compact spatial-spectral CNN + MLP branch for EEG bandpower features."""
    def __init__(self, in_dim: int = 120, embed_dim: int = 32, num_classes: int = 2):
        super().__init__()
        if in_dim != 120:
            raise ValueError(f"EEGBranchNet currently expects 4 x 30 features (120); received {in_dim}.")
        self.spatial_conv = nn.Sequential(
            nn.Conv1d(in_channels=4, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(16 * 8 + in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.Dropout(0.4),
            nn.Linear(64, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ELU(),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        spatial = self.spatial_conv(x.reshape(x.size(0), 4, 30))
        return self.fc(torch.cat([spatial, x], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


class fNIRSBranchNet(nn.Module):
    """Temporal-spatial fNIRS CNN plus multi-window statistical features."""
    def __init__(self, feat_dim: int = 432, embed_dim: int = 32, num_classes: int = 2):
        super().__init__()
        self.temp_conv = nn.Sequential(
            nn.Conv1d(in_channels=72, out_channels=32, kernel_size=15, stride=5, padding=7),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * 4 + feat_dim, 64),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.Dropout(0.4),
            nn.Linear(64, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ELU(),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward_features(self, x_feat: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        temporal = self.temp_conv(x_raw)
        return self.fc(torch.cat([temporal, x_feat], dim=1))

    def forward(self, x_feat: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x_feat, x_raw))


class GatedHybridBCINet(nn.Module):
    """EEG/fNIRS dual branch with a learned sigmoid fusion gate."""
    def __init__(self, eeg_dim: int = 120, fnirs_dim: int = 432, embed_dim: int = 32, num_classes: int = 2):
        super().__init__()
        self.eeg_branch = EEGBranchNet(in_dim=eeg_dim, embed_dim=embed_dim, num_classes=num_classes)
        self.fnirs_branch = fNIRSBranchNet(feat_dim=fnirs_dim, embed_dim=embed_dim, num_classes=num_classes)
        self.gate = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.Sigmoid())
        self.fusion_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(embed_dim * 3, num_classes))

    def forward_with_gate(self, x_eeg: torch.Tensor, x_fnirs_feat: torch.Tensor, x_fnirs_raw: torch.Tensor):
        z_eeg = self.eeg_branch.forward_features(x_eeg)
        z_fnirs = self.fnirs_branch.forward_features(x_fnirs_feat, x_fnirs_raw)
        gate = self.gate(torch.cat([z_eeg, z_fnirs], dim=1))
        fused = gate * z_eeg + (1.0 - gate) * z_fnirs
        joint = torch.cat([fused, z_eeg, z_fnirs], dim=1)
        return (
            self.fusion_head(joint),
            self.eeg_branch.classifier(z_eeg),
            self.fnirs_branch.classifier(z_fnirs),
            gate,
        )

    def forward(self, x_eeg: torch.Tensor, x_fnirs_feat: torch.Tensor, x_fnirs_raw: torch.Tensor):
        # Keep the original three-output API for existing training code.
        return self.forward_with_gate(x_eeg, x_fnirs_feat, x_fnirs_raw)[:3]


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred) * 100),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred) * 100),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0) * 100),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def evaluate_deep_subject(
    eeg_feats: np.ndarray,
    fnirs_feats: np.ndarray,
    X_fnirs_raw: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    epochs: int = 120,
    lr: float = 3e-3,
    patience: int = 15,
    validation_fraction: float = 0.2,
    random_state: int = 42,
):
    """Evaluate with nested validation-based early stopping inside each outer fold.

    Scalers are fitted on the inner training subset only. The outer test fold is
    never used for epoch selection. The returned metric values are based on
    out-of-fold predictions across the complete subject.
    """
    eeg_feats = np.asarray(eeg_feats, dtype=np.float32)
    fnirs_feats = np.asarray(fnirs_feats, dtype=np.float32)
    X_fnirs_raw = np.asarray(X_fnirs_raw, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if eeg_feats.ndim != 2 or eeg_feats.shape[1] != 120:
        raise ValueError(f"Expected EEG features shape (trials, 120); got {eeg_feats.shape}.")
    if fnirs_feats.ndim != 2 or fnirs_feats.shape[1] != 432:
        raise ValueError(f"Expected fNIRS features shape (trials, 432); got {fnirs_feats.shape}.")
    if X_fnirs_raw.ndim != 3 or X_fnirs_raw.shape[1] != 72:
        raise ValueError(f"Expected raw fNIRS shape (trials, 72, time); got {X_fnirs_raw.shape}.")
    if len({len(eeg_feats), len(fnirs_feats), len(X_fnirs_raw), len(y)}) != 1:
        raise ValueError("EEG/fNIRS arrays and labels have different trial counts.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"Expected both classes 0 and 1; got {np.unique(y).tolist()}.")
    if not all(np.isfinite(arr).all() for arr in (eeg_feats, fnirs_feats, X_fnirs_raw)):
        raise ValueError("Deep-learning inputs contain NaN or infinite values.")
    _, class_counts = np.unique(y, return_counts=True)
    if int(class_counts.min()) < n_splits:
        raise ValueError(f"Smallest class has {int(class_counts.min())} trials; cannot use {n_splits}-fold CV.")
    if not (0.05 <= validation_fraction <= 0.4):
        raise ValueError("validation_fraction must be between 0.05 and 0.4.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outer_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    pred_storage = {
        "EEG": np.full(len(y), -1, dtype=np.int64),
        "fNIRS": np.full(len(y), -1, dtype=np.int64),
        "Hybrid": np.full(len(y), -1, dtype=np.int64),
    }
    best_epochs: list[int] = []
    eeg_gate_means: list[float] = []

    for fold, (outer_train, outer_test) in enumerate(outer_cv.split(eeg_feats, y), start=1):
        fold_seed = random_state + fold
        torch.manual_seed(fold_seed)
        np.random.seed(fold_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(fold_seed)

        # Split the outer training partition before fitting any scaler.
        fit_idx, val_idx = train_test_split(
            outer_train,
            test_size=validation_fraction,
            random_state=fold_seed,
            stratify=y[outer_train],
        )
        if len(fit_idx) < 2 or len(val_idx) < 2:
            raise ValueError("Not enough trials for an inner train/validation split.")

        scaler_e = StandardScaler().fit(eeg_feats[fit_idx])
        scaler_f = StandardScaler().fit(fnirs_feats[fit_idx])
        Xe_fit = scaler_e.transform(eeg_feats[fit_idx])
        Xe_val = scaler_e.transform(eeg_feats[val_idx])
        Xe_test = scaler_e.transform(eeg_feats[outer_test])
        Xf_fit = scaler_f.transform(fnirs_feats[fit_idx])
        Xf_val = scaler_f.transform(fnirs_feats[val_idx])
        Xf_test = scaler_f.transform(fnirs_feats[outer_test])

        raw_mean = X_fnirs_raw[fit_idx].mean(axis=(0, 2), keepdims=True)
        raw_std = X_fnirs_raw[fit_idx].std(axis=(0, 2), keepdims=True) + 1e-8
        Xr_fit = (X_fnirs_raw[fit_idx] - raw_mean) / raw_std
        Xr_val = (X_fnirs_raw[val_idx] - raw_mean) / raw_std
        Xr_test = (X_fnirs_raw[outer_test] - raw_mean) / raw_std

        def tensor(values):
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        t_Xe_fit, t_Xe_val, t_Xe_test = tensor(Xe_fit), tensor(Xe_val), tensor(Xe_test)
        t_Xf_fit, t_Xf_val, t_Xf_test = tensor(Xf_fit), tensor(Xf_val), tensor(Xf_test)
        t_Xr_fit, t_Xr_val, t_Xr_test = tensor(Xr_fit), tensor(Xr_val), tensor(Xr_test)
        t_y_fit = torch.as_tensor(y[fit_idx], dtype=torch.long, device=device)
        t_y_val = torch.as_tensor(y[val_idx], dtype=torch.long, device=device)

        model = GatedHybridBCINet(
            eeg_dim=eeg_feats.shape[1],
            fnirs_dim=fnirs_feats.shape[1],
            embed_dim=32,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        criterion = nn.CrossEntropyLoss()
        best_val_loss = float("inf")
        best_state = None
        best_epoch = 0
        epochs_without_improvement = 0

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits_joint, logits_eeg, logits_fnirs = model(t_Xe_fit, t_Xf_fit, t_Xr_fit)
            train_loss = (
                criterion(logits_joint, t_y_fit)
                + 0.5 * criterion(logits_eeg, t_y_fit)
                + 0.5 * criterion(logits_fnirs, t_y_fit)
            )
            train_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_joint, val_eeg, val_fnirs = model(t_Xe_val, t_Xf_val, t_Xr_val)
                val_loss = (
                    criterion(val_joint, t_y_val)
                    + 0.5 * criterion(val_eeg, t_y_val)
                    + 0.5 * criterion(val_fnirs, t_y_val)
                ).item()

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

        if best_state is None:
            raise RuntimeError("Early stopping did not produce a best model checkpoint.")
        model.load_state_dict(best_state)
        best_epochs.append(best_epoch)
        model.eval()
        with torch.no_grad():
            logits_joint, logits_eeg, logits_fnirs, gate = model.forward_with_gate(t_Xe_test, t_Xf_test, t_Xr_test)
            eeg_gate_means.append(float(gate.mean().item()))
            prob_joint = torch.softmax(logits_joint, dim=1)
            prob_eeg = torch.softmax(logits_eeg, dim=1)
            prob_fnirs = torch.softmax(logits_fnirs, dim=1)
            pred_storage["EEG"][outer_test] = prob_eeg.argmax(dim=1).cpu().numpy()
            pred_storage["fNIRS"][outer_test] = prob_fnirs.argmax(dim=1).cpu().numpy()
            # The weights are kept as a fixed, explicitly documented ensemble.
            # Compare against logits_joint alone in an ablation before claiming
            # that this posterior ensemble is superior.
            prob_hybrid = 0.5 * prob_joint + 0.3 * prob_eeg + 0.2 * prob_fnirs
            pred_storage["Hybrid"][outer_test] = prob_hybrid.argmax(dim=1).cpu().numpy()

    if any(np.any(pred < 0) for pred in pred_storage.values()):
        raise RuntimeError("Some samples did not receive out-of-fold predictions.")
    metric_results = {name: _metrics(y, prediction) for name, prediction in pred_storage.items()}
    return {
        "EEG": metric_results["EEG"]["accuracy"],
        "fNIRS": metric_results["fNIRS"]["accuracy"],
        "Hybrid": metric_results["Hybrid"]["accuracy"],
        "metrics": metric_results,
        "best_epochs": best_epochs,
        "mean_best_epoch": float(np.mean(best_epochs)),
        "gate_statistics": {
            "mean_eeg_gate": float(np.mean(eeg_gate_means)),
            "mean_fnirs_gate": float(1.0 - np.mean(eeg_gate_means)),
            "note": "Gate means describe the average embedding-wise EEG contribution; they are not causal feature importance scores.",
        },
    }
