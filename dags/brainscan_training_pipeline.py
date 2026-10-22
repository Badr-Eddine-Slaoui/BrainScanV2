from datetime import datetime, timedelta
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Dict, List, Optional, Tuple

from airflow.decorators import dag, task

logger = logging.getLogger("airflow.task")

PROJECT_DIR = Path("/opt/project")
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "model"
REPORTS_DIR = PROJECT_DIR / "reports"
AIRFLOW_PYTHON = os.getenv("AIRFLOW_PYTHON", "/home/airflow/ml-venv/bin/python")


def resolve_current_run_id() -> str:
    for get_ctx_fn in [
        lambda: __import__("airflow.sdk.definitions.context", fromlist=["get_current_context"]).get_current_context(),
        lambda: __import__("airflow.operators.python", fromlist=["get_current_context"]).get_current_context(),
    ]:
        try:
            ctx = get_ctx_fn()
            if "dag_run" in ctx and hasattr(ctx["dag_run"], "run_id"):
                return str(ctx["dag_run"].run_id)
            if "run_id" in ctx:
                return str(ctx["run_id"])
        except Exception:
            continue
    return f"manual_run_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"


def get_or_create_dag_run_tag(reports_base: Path, models_base: Path, data_base: Optional[Path] = None, run_id: Optional[str] = None) -> str:
    reports_dags = reports_base / "dags"
    models_dags = models_base / "dags"
    data_dags = (data_base or (reports_base.parent / "data")) / "dags"
    reports_dags.mkdir(parents=True, exist_ok=True)
    models_dags.mkdir(parents=True, exist_ok=True)
    data_dags.mkdir(parents=True, exist_ok=True)

    active_run_id = run_id or resolve_current_run_id()
    mapping_file = reports_dags / ".run_mapping.json"
    lock_file = reports_dags / ".run_mapping.lock"

    with open(lock_file, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            mapping = {}
            if mapping_file.exists():
                try:
                    with open(mapping_file, "r", encoding="utf-8") as mf:
                        mapping = json.load(mf)
                except Exception:
                    mapping = {}

            if active_run_id in mapping:
                tag = str(mapping[active_run_id])
            else:
                existing_numbers = []
                for base in [reports_dags, models_dags, data_dags]:
                    if base.exists():
                        for item in base.iterdir():
                            if item.is_dir():
                                match = re.match(r"^dag-(\d+)$", item.name)
                                if match:
                                    existing_numbers.append(int(match.group(1)))
                for allocated_tag in mapping.values():
                    match = re.match(r"^dag-(\d+)$", str(allocated_tag))
                    if match:
                        existing_numbers.append(int(match.group(1)))

                next_num = max(existing_numbers, default=0) + 1
                tag = f"dag-{next_num}"
                mapping[active_run_id] = tag

                temp_file = reports_dags / f".run_mapping.tmp.{os.getpid()}"
                with open(temp_file, "w", encoding="utf-8") as mf:
                    json.dump(mapping, mf, indent=2)
                temp_file.replace(mapping_file)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)

    return tag


def get_run_artifact_paths(run_tag: str) -> Dict[str, Path]:
    paths = {
        "reports_classifier": REPORTS_DIR / "dags" / run_tag / "classifier",
        "reports_yolo": REPORTS_DIR / "dags" / run_tag / "yolo",
        "model_classifier": MODEL_DIR / "dags" / run_tag / "classifier",
        "model_classifier_production": MODEL_DIR / "dags" / run_tag / "classifier" / "production",
        "model_yolo": MODEL_DIR / "dags" / run_tag / "yolo",
        "data_classifier": DATA_DIR / "dags" / run_tag / "classifier",
        "data_yolo": DATA_DIR / "dags" / run_tag / "yolo",
        "data_processed": DATA_DIR / "dags" / run_tag / "processed",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


@dag(
    dag_id="brainscan_training_pipeline",
    description="BrainScan V2 Training Pipeline: InceptionV3 and YOLOv8 MLflow Production Workflows",
    schedule="@daily",
    start_date=datetime(2026, 10, 27),
    catchup=True,
    max_active_runs=1,
    tags=["brainscan", "v2", "classification", "yolo", "mlflow", "production"],
    default_args={
        "owner": "Badr Eddine Slaoui",
        "depends_on_past": False,
        "email_on_failure": False,
        "email_on_retry": False,
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    },
)
