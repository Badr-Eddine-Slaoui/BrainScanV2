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


def _bootstrap_production_metadata_from_registry() -> Tuple[bool, str]:
    model_name = os.getenv("MLFLOW_CLASSIFICATION_MODEL", "BrainScan_InceptionV3_FineTuning_BestLoss").strip()
    alias = os.getenv("MLFLOW_CLASSIFICATION_ALIAS", "production").strip()
    if not model_name:
        return False, "cannot bootstrap production metadata: MLFLOW_CLASSIFICATION_MODEL is not set"

    mlflow_reachable = False
    try:
        with urllib.request.urlopen(MLFLOW_TRACKING_URI, timeout=2):
            mlflow_reachable = True
    except Exception as exc:
        return False, f"cannot bootstrap production metadata: MLflow server unreachable at {MLFLOW_TRACKING_URI} ({exc})"

    if not mlflow_reachable:
        return False, f"cannot bootstrap production metadata: MLflow server unreachable at {MLFLOW_TRACKING_URI}"

    try:
        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        alias_ver_obj = client.get_model_version_by_alias(model_name, alias)
        if not alias_ver_obj or not getattr(alias_ver_obj, "version", None):
            return False, f"cannot bootstrap production metadata: no verified '{alias}' alias found for registered model '{model_name}'"

        resolved_version = str(alias_ver_obj.version)
        resolved_run_id = str(getattr(alias_ver_obj, "run_id", "") or "")
        if not resolved_run_id:
            return False, f"cannot bootstrap production metadata: model version {resolved_version} for '{model_name}' has no source run ID"

        exact_ver_obj = client.get_model_version(model_name, resolved_version)
        if not exact_ver_obj:
            return False, f"cannot bootstrap production metadata: model version {resolved_version} for '{model_name}' could not be retrieved by version"

        exact_version_str = str(getattr(exact_ver_obj, "version", "") or "")
        exact_run_id_str = str(getattr(exact_ver_obj, "run_id", "") or "")
        if exact_version_str != resolved_version or exact_run_id_str != resolved_run_id:
            return False, f"cannot bootstrap production metadata: identity mismatch between alias resolution ({resolved_version}, {resolved_run_id}) and exact version query ({exact_version_str}, {exact_run_id_str})"

        target_prod_dir = _get_target_production_dir()
        authoritative_path = target_prod_dir / "production_metadata.json"
        if authoritative_path.is_file():
            try:
                with open(str(authoritative_path), "r") as fh:
                    existing = json.load(fh)
                if _is_valid_production_metadata(existing):
                    ex_mod = str(existing.get("mlflow_registered_model", ""))
                    ex_ver = str(existing.get("mlflow_registered_version", ""))
                    ex_run = str(existing.get("mlflow_run_id", ""))
                    if ex_mod == model_name and ex_ver == resolved_version and ex_run == resolved_run_id:
                        ex_sel = existing.get("selection_metrics") or {}
                        ex_tst = existing.get("final_test_metrics") or {}
                        metrics_complete = (
                            "val_macro_f1" in ex_sel
                            and "val_tumor_recall" in ex_sel
                            and "test_macro_f1" in ex_tst
                            and "test_tumor_recall" in ex_tst
                        )
                        if metrics_complete:
                            return True, "authoritative metadata already consistent with verified registry identity"
            except Exception:
                pass

        sel_metrics, final_metrics, artifact_source = _find_run_isolated_metrics(
            model_name, resolved_version, resolved_run_id
        )

        run_metrics: Dict[str, Any] = {}
        try:
            run_obj = client.get_run(resolved_run_id)
            if run_obj and hasattr(run_obj, "data") and hasattr(run_obj.data, "metrics"):
                run_metrics = dict(run_obj.data.metrics)
        except Exception:
            pass

        for k in ["val_loss", "val_accuracy", "val_macro_f1", "val_tumor_recall"]:
            if (k not in sel_metrics or sel_metrics[k] is None) and k in run_metrics:
                sel_metrics[k] = float(run_metrics[k])

        for k in ["test_loss", "test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1", "test_tumor_recall"]:
            if (k not in final_metrics or final_metrics[k] is None) and k in run_metrics:
                final_metrics[k] = float(run_metrics[k])

        metric_source = artifact_source if artifact_source else ("mlflow_run" if run_metrics else "none")

        classes = load_class_names()
        record = {
            "architecture": "InceptionV3 (GoogLeNet V3)",
            "input_resolution": [224, 224, 3],
            "pixel_scaling": "[-1.0, 1.0] via InceptionV3 preprocess_input",
            "class_mapping": {idx: cls_name for idx, cls_name in enumerate(classes)},
            "classes": classes,
            "mlflow_registered_model": model_name,
            "mlflow_registered_version": int(resolved_version) if resolved_version.isdigit() else resolved_version,
            "mlflow_run_id": resolved_run_id,
            "production_alias": alias,
            "selection_basis": "Validation set — Highest Macro F1, Highest Tumor Recall, Lowest Validation Loss",
            "selection_metrics": sel_metrics,
            "final_test_metrics": final_metrics,
            "bootstrapped_from_registry": True,
            "metric_source": metric_source,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        target_prod_dir.mkdir(parents=True, exist_ok=True)
        temp_path = target_prod_dir / f".tmp_bootstrap_{os.getpid()}_{int(time.time()*1000)}.json"
        try:
            with open(str(temp_path), "w") as fh:
                json.dump(record, fh, indent=2)
            os.replace(str(temp_path), str(authoritative_path))
        except Exception as exc:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass
            return False, f"cannot bootstrap production metadata: failed writing metadata file atomically — {exc}"

        return True, f"successfully bootstrapped authoritative production metadata for {model_name} v{resolved_version} from MLflow registry"
    except Exception as exc:
        return False, f"cannot bootstrap production metadata: unexpected error — {exc}"


def _resolve_classification_model_name() -> str:
    explicit = os.getenv("MLFLOW_CLASSIFICATION_MODEL", "").strip()
    if explicit:
        return explicit
    meta = _read_production_metadata()
    if _is_valid_production_metadata(meta):
        return str(meta["mlflow_registered_model"])
    return ""


def load_classification_model() -> Tuple[Optional[Any], str]:
    meta = _read_production_metadata()
    if not _is_valid_production_metadata(meta):
        bootstrapped, bootstrap_reason = _bootstrap_production_metadata_from_registry()
        if bootstrapped:
            meta = _read_production_metadata()
        else:
            app_state["classification_model"] = None
            app_state["classification_status"] = "metadata_missing" if not meta else "metadata_invalid"
            app_state["classification_version"] = ""
            app_state["classification_run_id"] = ""
            app_state["classification_model_name"] = os.getenv("MLFLOW_CLASSIFICATION_MODEL", CLASSIFICATION_MODEL_NAME)
            app_state["classification_alias"] = CLASSIFICATION_MODEL_ALIAS
            return None, f"unavailable: {bootstrap_reason}"

    expected_model_name = str(meta["mlflow_registered_model"])
    expected_version = str(meta["mlflow_registered_version"])
    expected_run_id = str(meta["mlflow_run_id"])

    explicit_model = os.getenv("MLFLOW_CLASSIFICATION_MODEL", "").strip()
    if explicit_model and explicit_model != expected_model_name:
        app_state["classification_model"] = None
        app_state["classification_status"] = "model_name_mismatch"
        app_state["classification_version"] = ""
        app_state["classification_run_id"] = ""
        app_state["classification_model_name"] = explicit_model
        app_state["classification_alias"] = CLASSIFICATION_MODEL_ALIAS
        return None, f"unavailable: environment variable MLFLOW_CLASSIFICATION_MODEL='{explicit_model}' does not match authoritative production metadata model '{expected_model_name}'"

    mlflow_reachable = False
    try:
        with urllib.request.urlopen(MLFLOW_TRACKING_URI, timeout=2):
            mlflow_reachable = True
    except Exception:
        pass

    if mlflow_reachable:
        try:
            client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
            version_obj = client.get_model_version_by_alias(expected_model_name, CLASSIFICATION_MODEL_ALIAS)
            if not version_obj or not getattr(version_obj, "version", None):
                app_state["classification_model"] = None
                app_state["classification_status"] = "alias_not_found"
                app_state["classification_version"] = ""
                app_state["classification_run_id"] = ""
                app_state["classification_model_name"] = expected_model_name
                app_state["classification_alias"] = CLASSIFICATION_MODEL_ALIAS
                return None, f"unavailable: no verified '{CLASSIFICATION_MODEL_ALIAS}' alias found for '{expected_model_name}' in MLflow registry"

            actual_version = str(version_obj.version)
            actual_run_id = str(getattr(version_obj, "run_id", "") or "")

            if actual_version != expected_version:
                app_state["classification_model"] = None
                app_state["classification_status"] = "identity_mismatch"
                app_state["classification_version"] = ""
                app_state["classification_run_id"] = ""
                return None, f"unavailable: model identity mismatch: alias '{CLASSIFICATION_MODEL_ALIAS}' points to version '{actual_version}', but authoritative production metadata specifies version '{expected_version}'"

            if actual_run_id != expected_run_id:
                app_state["classification_model"] = None
                app_state["classification_status"] = "identity_mismatch"
                app_state["classification_version"] = ""
                app_state["classification_run_id"] = ""
                return None, f"unavailable: model identity mismatch: alias '{CLASSIFICATION_MODEL_ALIAS}' version '{actual_version}' has source run ID '{actual_run_id}', but authoritative production metadata specifies run ID '{expected_run_id}'"

            import mlflow.tensorflow
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            exact_model_uri = f"models:/{expected_model_name}/{actual_version}"
            model = mlflow.tensorflow.load_model(exact_model_uri)
            app_state["classification_model"] = model
            app_state["classification_status"] = "verified"
            app_state["classification_version"] = actual_version
            app_state["classification_run_id"] = actual_run_id
            app_state["classification_model_name"] = expected_model_name
            app_state["classification_alias"] = CLASSIFICATION_MODEL_ALIAS
            return model, f"{exact_model_uri} (verified version {actual_version}, run {actual_run_id})"
        except Exception as exc:
            app_state["classification_model"] = None
            app_state["classification_status"] = "load_failed"
            app_state["classification_version"] = ""
            app_state["classification_run_id"] = ""
            return None, f"unavailable: MLflow load failed for {expected_model_name} v{expected_version} — {exc}"

    enable_local_fallback = os.getenv("ENABLE_CLASSIFICATION_LOCAL_FALLBACK", "false").lower() == "true"
    if enable_local_fallback:
        candidate_paths = []
        for base in [MODEL_DIR / "dags", MODEL_DIR / "notebooks"]:
            if base.exists():
                for p in sorted(base.rglob("production/brainscan_inceptionv3_champion.keras"), key=lambda x: x.stat().st_mtime, reverse=True):
                    candidate_paths.append(p)

        for champion_path in candidate_paths:
            if champion_path.exists():
                try:
                    model = tf.keras.models.load_model(str(champion_path), compile=False)
                    app_state["classification_model"] = model
                    app_state["classification_status"] = "local_checkpoint"
                    app_state["classification_version"] = expected_version
                    app_state["classification_run_id"] = expected_run_id
                    app_state["classification_model_name"] = expected_model_name
                    app_state["classification_alias"] = CLASSIFICATION_MODEL_ALIAS
                    return model, f"{champion_path} (local checkpoint fallback)"
                except Exception as exc:
                    app_state["classification_model"] = None
                    app_state["classification_status"] = "load_failed"
                    app_state["classification_version"] = ""
                    app_state["classification_run_id"] = ""
                    return None, f"unavailable: local champion load failed for {champion_path} — {exc}"

        app_state["classification_model"] = None
        app_state["classification_status"] = "unavailable"
        app_state["classification_version"] = ""
        app_state["classification_run_id"] = ""
        return None, "unavailable: local champion checkpoint file not found"

    app_state["classification_model"] = None
    app_state["classification_status"] = "mlflow_unreachable" if not mlflow_reachable else "unavailable"
    app_state["classification_version"] = ""
    app_state["classification_run_id"] = ""
    return None, "unavailable: MLflow is unreachable and local fallback is not enabled"


