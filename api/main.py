import base64
from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
from mlflow.tracking import MlflowClient

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel
import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import preprocess_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "model"
def _get_candidate_production_dirs() -> List[Path]:
    dirs = []
    for base in [MODEL_DIR / "dags", MODEL_DIR / "notebooks"]:
        if base.exists():
            for p in sorted(base.rglob("classifier/production"), key=lambda x: x.stat().st_mtime, reverse=True):
                if p.is_dir():
                    dirs.append(p)
    return dirs

def _get_target_production_dir() -> Path:
    target_model = os.getenv("MLFLOW_CLASSIFICATION_MODEL", "").strip()
    for base in [MODEL_DIR / "dags", MODEL_DIR / "notebooks"]:
        if base.exists():
            for p in sorted(base.rglob("production/production_metadata.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    with open(str(p), "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    if str(data.get("mlflow_registered_model", "")) == target_model:
                        return p.parent
                except Exception:
                    continue
    dags_base = MODEL_DIR / "dags"
    if dags_base.exists():
        dag_dirs = sorted(
            [d for d in dags_base.iterdir() if d.is_dir() and d.name.startswith("dag-")],
            key=lambda x: int(x.name.split("-")[-1]) if x.name.split("-")[-1].isdigit() else 0,
            reverse=True
        )
        if dag_dirs:
            target = dag_dirs[0] / "classifier" / "production"
            target.mkdir(parents=True, exist_ok=True)
            return target
    target = MODEL_DIR / "dags" / "dag-1" / "classifier" / "production"
    target.mkdir(parents=True, exist_ok=True)
    return target
YOLO_DIR = MODEL_DIR / "yolo"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
CLASSIFICATION_MODEL_NAME = os.getenv("MLFLOW_CLASSIFICATION_MODEL", "")
CLASSIFICATION_MODEL_ALIAS = os.getenv("MLFLOW_CLASSIFICATION_ALIAS", "production")
YOLO_MODEL_NAME = os.getenv("MLFLOW_YOLO_MODEL", "BrainScan_YOLOv8_Detection")
YOLO_MODEL_ALIAS = os.getenv("MLFLOW_YOLO_ALIAS", "production")

CLASS_COLORS = {
    "Glioma": (231, 76, 60),
    "Meningioma": (52, 152, 219),
    "No Tumor": (46, 204, 113),
    "Pituitary": (243, 156, 18),
}
DEFAULT_COLOR = (155, 89, 182)

import time

app_state: Dict[str, Any] = {
    "classification_model": None,
    "detection_model": None,
    "classification_source": None,
    "detection_source": None,
    "classification_status": "unavailable",
    "detection_status": "unavailable",
    "classification_model_name": CLASSIFICATION_MODEL_NAME,
    "detection_model_name": YOLO_MODEL_NAME,
    "classification_version": "",
    "detection_version": "",
    "classification_run_id": "",
    "detection_run_id": "",
    "classification_alias": CLASSIFICATION_MODEL_ALIAS,
    "detection_alias": YOLO_MODEL_ALIAS,
    "detection_input_size": None,
    "detection_hyperparameters": {},
    "class_names": ["Glioma", "Meningioma", "No Tumor", "Pituitary"],
    "last_refresh_attempt": 0.0,
}


def load_class_names() -> List[str]:
    for candidate in sorted(MODEL_DIR.rglob("production/label_classes.npy"), key=str, reverse=True):
        try:
            return list(np.load(str(candidate), allow_pickle=True))
        except Exception:
            continue
    for candidate in sorted((PROJECT_ROOT / "data").rglob("**/processed/label_classes.npy"), key=str, reverse=True):
        try:
            return list(np.load(str(candidate), allow_pickle=True))
        except Exception:
            continue
    return ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


def _find_all_production_metadata() -> List[Tuple[Path, Dict[str, Any]]]:
    candidates = []
    for base in [MODEL_DIR / "dags", MODEL_DIR / "notebooks"]:
        if base.exists():
            for p in sorted(base.rglob("production/production_metadata.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    with open(str(p), "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    if _is_valid_production_metadata(data):
                        candidates.append((p, data))
                except Exception:
                    continue
    return candidates

def _read_production_metadata() -> Optional[Dict[str, Any]]:
    candidates = _find_all_production_metadata()
    if not candidates:
        return None

    target_model = os.getenv("MLFLOW_CLASSIFICATION_MODEL", "").strip()
    matched_path: Optional[Path] = None
    meta: Optional[Dict[str, Any]] = None

    if target_model:
        for p, d in candidates:
            if str(d.get("mlflow_registered_model", "")) == target_model:
                matched_path = p
                meta = d
                break
    elif candidates:
        matched_path, meta = candidates[0]

    if not meta or not matched_path:
        return None

    sel = meta.get("selection_metrics") or {}
    test_m = meta.get("final_test_metrics") or {}

    need_enrich = (
        not sel.get("val_macro_f1")
        or not sel.get("val_tumor_recall")
        or not test_m.get("test_macro_f1")
        or not test_m.get("test_tumor_recall")
    )
    if need_enrich:
        rec_sel, rec_test, _ = _find_run_isolated_metrics(
            str(meta.get("mlflow_registered_model", "")),
            str(meta.get("mlflow_registered_version", "")),
            str(meta.get("mlflow_run_id", "")),
        )
        run_metrics = {}
        run_id = str(meta.get("mlflow_run_id", ""))
        if run_id:
            try:
                client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
                run_obj = client.get_run(run_id)
                if run_obj and hasattr(run_obj, "data") and hasattr(run_obj.data, "metrics"):
                    run_metrics = dict(run_obj.data.metrics)
            except Exception:
                pass

        updated = False
        for k in ["val_loss", "val_accuracy", "val_macro_f1", "val_tumor_recall"]:
            if (k not in sel or sel[k] is None) and k in rec_sel:
                sel[k] = rec_sel[k]
                updated = True
            elif (k not in sel or sel[k] is None) and k in run_metrics:
                sel[k] = float(run_metrics[k])
                updated = True

        for k in ["test_loss", "test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1", "test_tumor_recall"]:
            if (k not in test_m or test_m[k] is None) and k in rec_test:
                test_m[k] = rec_test[k]
                updated = True
            elif (k not in test_m or test_m[k] is None) and k in run_metrics:
                test_m[k] = float(run_metrics[k])
                updated = True

        meta["selection_metrics"] = sel
        meta["final_test_metrics"] = test_m

        if updated:
            try:
                with open(str(matched_path), "w", encoding="utf-8") as out_fh:
                    json.dump(meta, out_fh, indent=2)
            except Exception:
                pass

    return meta


def _is_valid_production_metadata(meta: Optional[Dict[str, Any]]) -> bool:
    if not meta or not isinstance(meta, dict):
        return False
    reg_model = meta.get("mlflow_registered_model")
    reg_ver = meta.get("mlflow_registered_version")
    run_id = meta.get("mlflow_run_id")
    if not reg_model or not isinstance(reg_model, str) or not reg_model.strip():
        return False
    if reg_ver is None or str(reg_ver).strip() in ("", "null", "None"):
        return False
    if run_id is None or str(run_id).strip() in ("", "null", "None"):
        return False
    return True


def _find_run_isolated_metrics(
    model_name: str,
    resolved_version: str,
    resolved_run_id: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    SEL_KEYS = {"val_loss", "val_accuracy", "val_macro_f1", "val_tumor_recall"}
    TEST_KEYS = {
        "test_loss", "test_accuracy", "test_macro_precision",
        "test_macro_recall", "test_macro_f1", "test_tumor_recall",
    }
    ver_str = str(resolved_version)
    for candidate in sorted(MODEL_DIR.rglob("production/production_metadata.json"), key=str, reverse=True):
        try:
            with open(str(candidate), "r") as fh:
                d = json.load(fh)
        except Exception:
            continue
        c_model = str(d.get("mlflow_registered_model", ""))
        c_ver = str(d.get("mlflow_registered_version", ""))
        c_run = str(d.get("mlflow_run_id", ""))
        if c_model != model_name or c_ver != ver_str or c_run != resolved_run_id:
            continue
        raw_sel = d.get("selection_metrics") or {}
        raw_tst = d.get("final_test_metrics") or {}
        sel: Dict[str, Any] = {}
        tst: Dict[str, Any] = {}
        for k in SEL_KEYS:
            if k in raw_sel and raw_sel[k] is not None:
                sel[k] = float(raw_sel[k])
        for k in TEST_KEYS:
            if k in raw_tst and raw_tst[k] is not None:
                tst[k] = float(raw_tst[k])
        return sel, tst, str(candidate)
    return {}, {}, ""


