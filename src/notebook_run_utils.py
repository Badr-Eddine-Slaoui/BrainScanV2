import fcntl
import json
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple


def get_or_create_notebook_run_tag(reports_base: Path, models_base: Path, data_base: Optional[Path] = None) -> str:
    reports_nb = reports_base / "notebooks"
    models_nb = models_base / "notebooks"
    data_nb = (data_base or (reports_base.parent / "data")) / "notebooks"
    reports_nb.mkdir(parents=True, exist_ok=True)
    models_nb.mkdir(parents=True, exist_ok=True)
    data_nb.mkdir(parents=True, exist_ok=True)

    status_file = reports_nb / ".run_status.json"
    lock_file = reports_nb / ".run_mapping.lock"

    with open(lock_file, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            status = {}
            if status_file.exists():
                try:
                    with open(status_file, "r", encoding="utf-8") as sf:
                        status = json.load(sf)
                except Exception:
                    status = {}

            existing_numbers = []
            for base in [reports_nb, models_nb, data_nb]:
                if base.exists():
                    for item in base.iterdir():
                        if item.is_dir():
                            match = re.match(r"^run-(\d+)$", item.name)
                            if match:
                                existing_numbers.append(int(match.group(1)))
            for run_key in status.keys():
                match = re.match(r"^run-(\d+)$", str(run_key))
                if match:
                    existing_numbers.append(int(match.group(1)))

            current_num = max(existing_numbers, default=1)
            required = ["notebook-1", "notebook-2", "notebook-3", "notebook-4", "notebook-5", "notebook-6"]

            for num in sorted(set(existing_numbers)):
                tag = f"run-{num}"
                disk_done = []
                run_dir = reports_nb / tag
                for nb_idx in range(1, 7):
                    nb_name = f"notebook-{nb_idx}"
                    cat = "yolo" if nb_idx in [5, 6] else "classifier"
                    if (run_dir / cat / f"{nb_name}.done").exists():
                        disk_done.append(nb_name)
                status[tag] = {"completed_notebooks": disk_done}

            current_tag = f"run-{current_num}"
            current_completed = status.get(current_tag, {}).get("completed_notebooks", [])

            if all(nb in current_completed for nb in required):
                current_num += 1
                current_tag = f"run-{current_num}"
                status[current_tag] = {"completed_notebooks": []}

            temp_file = reports_nb / f".run_status.tmp.{os.getpid()}"
            with open(temp_file, "w", encoding="utf-8") as sf:
                json.dump(status, sf, indent=2)
            temp_file.replace(status_file)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)

    return current_tag


def get_notebook_artifact_paths(run_tag: str, reports_base: Path, models_base: Path, data_base: Optional[Path] = None) -> Dict[str, Path]:
    data_root = data_base or (reports_base.parent / "data")
    paths = {
        "reports_classifier": reports_base / "notebooks" / run_tag / "classifier",
        "reports_yolo": reports_base / "notebooks" / run_tag / "yolo",
        "model_classifier": models_base / "notebooks" / run_tag / "classifier",
        "model_classifier_production": models_base / "notebooks" / run_tag / "classifier" / "production",
        "model_yolo": models_base / "notebooks" / run_tag / "yolo",
        "data_classifier": data_root / "notebooks" / run_tag / "classifier",
        "data_yolo": data_root / "notebooks" / run_tag / "yolo",
        "data_processed": data_root / "notebooks" / run_tag / "processed",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def record_notebook_completion(run_tag: str, notebook_name: str, reports_base: Path) -> None:
    reports_nb = reports_base / "notebooks"
    reports_nb.mkdir(parents=True, exist_ok=True)
    status_file = reports_nb / ".run_status.json"
    lock_file = reports_nb / ".run_mapping.lock"

    nb_num = int(notebook_name.split("-")[-1])
    category = "yolo" if nb_num in [5, 6] else "classifier"
    marker_dir = reports_nb / run_tag / category
    marker_dir.mkdir(parents=True, exist_ok=True)
    marker_file = marker_dir / f"{notebook_name}.done"
    marker_file.touch(exist_ok=True)

    with open(lock_file, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            status = {}
            if status_file.exists():
                try:
                    with open(status_file, "r", encoding="utf-8") as sf:
                        status = json.load(sf)
                except Exception:
                    status = {}

            if run_tag not in status:
                status[run_tag] = {"completed_notebooks": []}

            completed = set(status[run_tag].get("completed_notebooks", []))
            completed.add(notebook_name)
            sorted_completed = sorted(list(completed), key=lambda x: int(x.split("-")[-1]) if "-" in x and x.split("-")[-1].isdigit() else 0)
            status[run_tag]["completed_notebooks"] = sorted_completed

            temp_file = reports_nb / f".run_status.tmp.{os.getpid()}"
            with open(temp_file, "w", encoding="utf-8") as sf:
                json.dump(status, sf, indent=2)
            temp_file.replace(status_file)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
