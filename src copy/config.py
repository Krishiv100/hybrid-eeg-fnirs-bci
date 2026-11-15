"""Central configuration for the hybrid EEG-fNIRS BCI project.

Keep dataset paths relative to the repository root. Environment variables may
be used to override paths without editing source code.
"""
from pathlib import Path
import json
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EEG_BIDS_ROOT = Path(os.getenv("EEG_BIDS_ROOT", PROJECT_ROOT / "nm000267_v1.0.3"))
FNIRS_RAW_ROOT = Path(os.getenv("FNIRS_RAW_ROOT", PROJECT_ROOT / "NIRS_01-29"))

PROCESSED_DIR = PROJECT_ROOT / "processed"
EEG_EPOCHS_DIR = PROCESSED_DIR / "eeg_epochs"
FNIRS_EPOCHS_DIR = PROCESSED_DIR / "fnirs_epochs"
FEATURES_DIR = PROCESSED_DIR / "features"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_DIR = OUTPUTS_DIR / "results"
FIGURES_DIR = OUTPUTS_DIR / "figures"

for directory in (
    EEG_EPOCHS_DIR,
    FNIRS_EPOCHS_DIR,
    FEATURES_DIR,
    OUTPUTS_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

SUBJECTS = [str(i) for i in range(1, 30)]
MI_SESSIONS = ["0imagery", "2imagery", "4imagery"]
MA_SESSIONS = ["1arithmetic", "3arithmetic", "5arithmetic"]

# The original repository uses task='imagery' for all EEG BIDSPath objects.
# Keep that as the default until the dataset's actual BIDS filenames confirm
# otherwise. Override with EEG_TASK_ENTITY=... when the BIDS task entity differs.
EEG_TASK_ENTITY = os.getenv("EEG_TASK_ENTITY", "imagery")

# Optional explicit event mappings for datasets that use opaque marker labels
# such as T1/T2. Example: EEG_EVENT_LABEL_MAP_MI='{"T1":0,"T2":1}'.
def _read_event_map(env_name: str) -> dict[str, int]:
    raw = os.getenv(env_name, "{}").strip()
    try:
        mapping = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{env_name} must contain a JSON object: {exc}") from exc
    if not isinstance(mapping, dict) or any(int(value) not in (0, 1) for value in mapping.values()):
        raise ValueError(f"{env_name} must map annotation names to 0 or 1.")
    return {str(key): int(value) for key, value in mapping.items()}

EEG_EVENT_LABEL_MAP_MI = _read_event_map("EEG_EVENT_LABEL_MAP_MI")
EEG_EVENT_LABEL_MAP_MA = _read_event_map("EEG_EVENT_LABEL_MAP_MA")

EEG_SFREQ = 200.0
EEG_LOW_CUT = 0.5
EEG_HIGH_CUT = 45.0
EPOCH_TMIN = 0.0
EPOCH_TMAX = 10.0

FREQ_BANDS = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

FNIRS_SFREQ_FALLBACK = 10.0
FNIRS_LOW_CUT = 0.01
FNIRS_HIGH_CUT = 0.1
FNIRS_EPOCH_TMAX = 15.0
FNIRS_BASELINE_SECONDS = 2.0
FNIRS_DPF = 6.0
FNIRS_SOURCE_DETECTOR_DISTANCE_CM = 3.0
# This order is inherited from the original implementation and MUST be
# confirmed against the dataset's channel metadata before scientific use.
FNIRS_WAVELENGTHS_NM = (760, 850)
