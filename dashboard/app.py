"""Local FastAPI backend for the Hybrid EEG-fNIRS research dashboard.

Run from the repository root:
    uvicorn dashboard.app:app --reload
"""
from __future__ import annotations

import json
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.benchmark import run_classical_benchmark
from src.config import EEG_BIDS_ROOT, FNIRS_RAW_ROOT, RESULTS_DIR

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="NeuroFusion BCI Research Dashboard",
    version="1.0.0",
    description="Local dashboard for real EEG-fNIRS preprocessing and model benchmarking.",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

JOBS: dict[str, dict] = {}


class BenchmarkRequest(BaseModel):
    task: Literal["ma", "mi"] = "ma"
    subjects: list[str] = Field(default_factory=lambda: ["1", "2", "3", "4", "5"], min_length=1, max_length=29)
    folds: int = Field(default=5, ge=2, le=10)


def _dataset_status() -> dict:
    return {
        "eeg_available": EEG_BIDS_ROOT.is_dir(),
        "fnirs_available": FNIRS_RAW_ROOT.is_dir(),
        "eeg_directory": EEG_BIDS_ROOT.name,
        "fnirs_directory": FNIRS_RAW_ROOT.name,
    }


def _execute_benchmark(job_id: str, request: BenchmarkRequest) -> None:
    JOBS[job_id].update(status="running", started_at=datetime.now(timezone.utc).isoformat())

    def progress(done: int, total: int, message: str) -> None:
        JOBS[job_id].update(progress=int(done), total=int(total), message=message)

    try:
        result = run_classical_benchmark(
            request.subjects,
            task_type=request.task,
            n_splits=request.folds,
            progress_callback=progress,
        )
        JOBS[job_id].update(
            status="completed",
            progress=len(request.subjects),
            total=len(request.subjects),
            message="Benchmark complete",
            finished_at=datetime.now(timezone.utc).isoformat(),
            result=result,
        )
    except Exception as exc:  # Store the error so the browser can display it.
        JOBS[job_id].update(
            status="failed",
            message=str(exc),
            traceback=traceback.format_exc(limit=8),
            finished_at=datetime.now(timezone.utc).isoformat(),
        )


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    status = _dataset_status()
    status["ready_for_real_benchmark"] = status["eeg_available"] and status["fnirs_available"]
    return status


@app.get("/api/results")
def results(task: Literal["ma", "mi"] = "ma"):
    path = RESULTS_DIR / f"classical_{task}.json"
    if not path.exists():
        return {"source": "none", "task": task, "message": "No saved real experiment found. Run a benchmark or load the demo preview."}
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Could not read results file: {exc}") from exc
    if record.get("source") != "experiment":
        raise HTTPException(status_code=409, detail="The saved result file is not marked as a real experiment.")
    return record


@app.get("/api/demo")
def demo_preview():
    """Synthetic data for UI demonstration only; never saved as experiment results."""
    return {
        "source": "demo",
        "task": "ma",
        "task_label": "Mental Arithmetic",
        "protocol": {"name": "synthetic_preview", "note": "Illustrative values only. Not generated from participant recordings."},
        "dataset": {"n_subjects": 5, "subjects": ["DEMO-01", "DEMO-02", "DEMO-03", "DEMO-04", "DEMO-05"]},
        "summary": {
            "Shrinkage_LDA": {
                "EEG": {"accuracy_mean": 78.0, "accuracy_std": 4.2, "balanced_accuracy_mean": 77.0, "macro_f1_mean": 76.0},
                "fNIRS": {"accuracy_mean": 72.0, "accuracy_std": 5.0, "balanced_accuracy_mean": 71.0, "macro_f1_mean": 70.0},
                "Hybrid": {"accuracy_mean": 82.0, "accuracy_std": 3.8, "balanced_accuracy_mean": 81.0, "macro_f1_mean": 80.0},
            },
            "SVM_RBF": {
                "EEG": {"accuracy_mean": 80.0, "accuracy_std": 3.5, "balanced_accuracy_mean": 79.0, "macro_f1_mean": 78.0},
                "fNIRS": {"accuracy_mean": 74.0, "accuracy_std": 4.8, "balanced_accuracy_mean": 73.0, "macro_f1_mean": 72.0},
                "Hybrid": {"accuracy_mean": 84.0, "accuracy_std": 3.4, "balanced_accuracy_mean": 83.0, "macro_f1_mean": 82.0},
            },
            "Random_Forest": {
                "EEG": {"accuracy_mean": 76.0, "accuracy_std": 4.5, "balanced_accuracy_mean": 75.0, "macro_f1_mean": 74.0},
                "fNIRS": {"accuracy_mean": 70.0, "accuracy_std": 5.2, "balanced_accuracy_mean": 69.0, "macro_f1_mean": 68.0},
                "Hybrid": {"accuracy_mean": 79.0, "accuracy_std": 4.1, "balanced_accuracy_mean": 78.0, "macro_f1_mean": 77.0},
            },
        },
        "subjects": [],
    }


@app.post("/api/benchmark", status_code=202)
def start_benchmark(request: BenchmarkRequest, background_tasks: BackgroundTasks):
    dataset_status = _dataset_status()
    if not dataset_status["ready_for_real_benchmark"]:
        raise HTTPException(
            status_code=400,
            detail=(
                "Raw datasets were not found. Place the EEG BIDS folder and extracted NIRS_01-29 folder "
                "in the repository root, or set EEG_BIDS_ROOT and FNIRS_RAW_ROOT environment variables."
            ),
        )
    cleaned_subjects = [str(subject).strip() for subject in request.subjects]
    if any(not subject.isdigit() or not (1 <= int(subject) <= 29) for subject in cleaned_subjects):
        raise HTTPException(status_code=422, detail="Subject IDs must be numbers between 1 and 29.")
    if len(set(cleaned_subjects)) != len(cleaned_subjects):
        raise HTTPException(status_code=422, detail="Duplicate subject IDs are not allowed.")

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "total": len(cleaned_subjects),
        "message": "Queued",
        "task": request.task,
        "subjects": cleaned_subjects,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    cleaned_request = request.model_copy(update={"subjects": cleaned_subjects})
    background_tasks.add_task(_execute_benchmark, job_id, cleaned_request)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found. Jobs are stored in memory for this server session.")
    return job
