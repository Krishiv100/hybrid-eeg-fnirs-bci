# Hybrid EEG-fNIRS BCI — code upgrade pack

This folder contains replacement/new files for the repository:

`https://github.com/Krishiv100/hybrid-eeg-fnirs-bci`

It is a local patch pack; it does not modify or push commits to GitHub.

## 1. What each change fixes

| Problem in the original code | File in this pack | Fix |
|---|---|---|
| Unknown EEG event names were silently assigned to the right-hand class | `src/preprocess_eeg.py` | Strict mapping; unknown markers are ignored and an informative error is raised if both classes are not found. Supports explicit task-specific T1/T2 mappings. |
| EEG sampling frequency was assumed to be 200 Hz | `src/preprocess_eeg.py`, `src/features.py` | Checks the original rate, resamples to 200 Hz, and validates the PSD frequency bands. |
| fNIRS baseline could be empty and incomplete trials were edge-padded | `src/preprocess_fnirs.py` | Validates optical intensity, filters with SOS coefficients, requires a real pre-stimulus baseline, and rejects incomplete epochs rather than repeating the final sample. |
| Wavelength order / MBLL assumptions were implicit | `src/preprocess_fnirs.py`, `src/config.py` | Makes the 760/850 nm order, DPF, and source-detector distance explicit and documents that they must be verified from the dataset metadata. |
| Feature extraction did not consistently validate shapes or NaNs | `src/features.py` | Checks tensor dimensions, sampling rates, time-window lengths, and finite values. |
| Hybrid result was an arbitrary weighted probability blend, despite being described as stacking | `src/classical_ml.py` | Uses true out-of-fold probabilities inside each outer fold to train a logistic-regression stacking model. Scaling and selection occur inside training folds. |
| Results lacked balanced metrics and per-fold traceability | `src/classical_ml.py`, `src/benchmark.py`, `scripts/02_train_classical.py` | Saves accuracy, balanced accuracy, macro-F1, precision, recall, confusion matrices, subject-level and fold-level records to JSON/CSV. |
| Hardcoded chart values could become stale | `scripts/04_generate_plots.py` | Reads saved real experiment JSON instead of hardcoded scores. |
| No unseen-subject / cross-session evaluation | `scripts/05_loso_evaluation.py`, `scripts/06_session_holdout_evaluation.py` | Adds leave-one-subject-out and leave-one-session-out protocols. |
| Deep model trained for a fixed number of epochs and scaled before validation split | `src/deep_models.py` | Splits train/validation inside each outer fold, fits scalers only on the inner training partition, and applies early stopping. |
| No interactive local front end / API | `dashboard/` | Adds a responsive FastAPI dashboard, real benchmark runner, progress status, saved results view, and clearly marked synthetic demo preview. |

## 2. Copy files into your repository

Unzip this pack. From PowerShell, assuming the extracted folder is named `hybrid_bci_upgrade` and your repository is the current directory:

```powershell
Copy-Item .\hybrid_bci_upgrade\src\* .\src\ -Recurse -Force
Copy-Item .\hybrid_bci_upgrade\scripts\* .\scripts\ -Recurse -Force
Copy-Item .\hybrid_bci_upgrade\dashboard .\ -Recurse -Force
Copy-Item .\hybrid_bci_upgrade\tests .\ -Recurse -Force
Copy-Item .\hybrid_bci_upgrade\requirements-upgrade.txt .\ -Force
```

This replaces the named `src` files and scripts `02`, `03`, and `04`, and adds scripts `05` and `06` plus the dashboard. Keep your original raw data folders out of Git; they are large and may contain sensitive participant recordings.

## 3. Install dependencies

Use a dedicated environment for this project. From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-upgrade.txt
```

If you already have a working environment with MNE, MNE-BIDS, NumPy, SciPy, scikit-learn, PyTorch, FastAPI, and Uvicorn, you can install only the missing packages.

## 4. Verify event names before running a model

Run the repository's existing inspection script:

```powershell
python scripts/01_inspect_data.py
```

Look at the printed `event_id` / annotation names. The new EEG preprocessing recognises descriptive names such as `left_hand`, `right_hand`, `arithmetic`, `active`, `baseline`, and `rest`.

**Do not guess the meaning of markers such as `T1` and `T2`.** Check the dataset documentation or event annotations first. Once you have verified their meaning, set the task-specific map in PowerShell. Example syntax only:

```powershell
$env:EEG_EVENT_LABEL_MAP_MI='{"T1":0,"T2":1}'
$env:EEG_EVENT_LABEL_MAP_MA='{"T1":0,"T2":1}'
```

Use the example only if it is confirmed that T1 means class 0 and T2 means class 1 for that task. The MA convention in this repository is arithmetic=0 and rest/baseline=1; the MI convention is left=0 and right=1.

The BIDS `task` entity defaults to `imagery` because that is what the original repository used. Verify the actual filenames / BIDS metadata. Override it if necessary:

```powershell
$env:EEG_TASK_ENTITY='imagery'
```

## 5. Run experiments

Start with a small subset:

```powershell
python scripts/02_train_classical.py --task ma --subjects 1 2 3 --folds 5
python scripts/02_train_classical.py --task mi --subjects 1 2 3 --folds 5
```

Run the deep model with validation-based early stopping:

```powershell
python scripts/03_train_deep_learning.py --task ma --subjects 1 2 3 --epochs 120 --patience 15
```

Run generalisation checks:

```powershell
python scripts/05_loso_evaluation.py --task ma --subjects 1 2 3 4 5
python scripts/06_session_holdout_evaluation.py --task ma --subjects 1 2 3
```

Generate plots from saved real benchmark files:

```powershell
python scripts/04_generate_plots.py --task ma --model Shrinkage_LDA --subject 1
```

Results are stored under `outputs/results/`; plots are stored under `outputs/figures/`.

## 6. Launch the interactive frontend + backend

Run this from the repository root:

```powershell
uvicorn dashboard.app:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

The dashboard can:
- check whether the local EEG and fNIRS dataset folders exist;
- show a saved real experiment result;
- launch the classical nested-stacking benchmark and report progress;
- display subject-level metrics and evaluation protocol;
- load a **synthetic preview** to demonstrate the interface.

The synthetic preview is explicitly labelled and is not written to the experiment-results folder. The current dashboard runs the classical benchmark; it does not start PyTorch deep-model training.

The API is intended for local use only. It has no authentication and should not be exposed directly to the public internet.

## 7. Scientific checks still required before claiming results

The replacement code adds safeguards, but it cannot verify the dataset's acquisition metadata from source code alone. Before interpreting results:

1. Confirm the EEG event-marker meanings and BIDS `task` entity.
2. Confirm fNIRS channel ordering, wavelengths, source-detector distance, DPF, units, and marker timestamps against the dataset documentation.
3. Inspect dropped/rejected EEG epochs and any incomplete fNIRS trials. If a trial exists in one modality but not the other, reconcile the same trial in both modalities; do not silently remove it from only one side.
4. Compare within-subject random-fold, leave-one-session-out, and leave-one-subject-out results. These answer different generalisation questions and must be reported separately.
5. Run ablations: EEG-only, fNIRS-only, feature concatenation, probability-level fusion, and the gated network. Report mean and standard deviation over subjects/seeds, balanced accuracy, macro-F1, and confusion matrices.
6. This is currently an **offline analysis pipeline**, not a real-time closed-loop BCI. Zero-phase filtering and full-epoch feature extraction use data from the complete recording window. Do not claim real-time latency or online control without implementing a streaming acquisition, causal filtering, and closed-loop validation layer.
7. Do not describe the local dashboard as a clinical BCI or use its output for diagnosis. It is a research visualisation tool.

## 8. Important implementation notes

- The upgraded classical `Hybrid` score is an out-of-fold probability stacking result, not the old hand-weighted probability formula.
- `scripts/05_loso_evaluation.py` is the participant-independent check. Its preprocessing/feature selection is fitted on training participants only. Hyperparameter tuning should later be nested by subject if you begin tuning model parameters.
- The fNIRS MBLL extinction coefficients and channel order are intentionally inherited from the original repository. They have not been independently validated against the raw dataset metadata.
- If the strict fNIRS loader raises an incomplete-trial or baseline error, do not restore the old edge-padding behaviour. First identify the matching EEG/fNIRS trial and decide on a consistent exclusion rule.
