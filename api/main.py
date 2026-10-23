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


def load_detection_model() -> Tuple[Optional[Any], str]:
    if not YOLO_MODEL_NAME:
        app_state["detection_model"] = None
        app_state["detection_status"] = "unavailable"
        app_state["detection_version"] = ""
        app_state["detection_run_id"] = ""
        app_state["detection_input_size"] = None
        app_state["detection_hyperparameters"] = {}
        return None, "unavailable: MLFLOW_YOLO_MODEL is not set"

    mlflow_reachable = False
    try:
        with urllib.request.urlopen(MLFLOW_TRACKING_URI, timeout=2):
            mlflow_reachable = True
    except Exception:
        pass

    if mlflow_reachable:
        try:
            client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
            ver_obj = client.get_model_version_by_alias(YOLO_MODEL_NAME, YOLO_MODEL_ALIAS)
            if not ver_obj or not getattr(ver_obj, "version", None):
                app_state["detection_model"] = None
                app_state["detection_status"] = "alias_not_found"
                app_state["detection_version"] = ""
                app_state["detection_run_id"] = ""
                app_state["detection_input_size"] = None
                app_state["detection_hyperparameters"] = {}
                return None, f"unavailable: no verified '{YOLO_MODEL_ALIAS}' alias found for '{YOLO_MODEL_NAME}' in MLflow registry"

            verified_ver = str(ver_obj.version)
            verified_run_id = str(getattr(ver_obj, "run_id", "") or "")

            exact_ver_obj = client.get_model_version(YOLO_MODEL_NAME, verified_ver)
            if not exact_ver_obj:
                app_state["detection_model"] = None
                app_state["detection_status"] = "identity_mismatch"
                app_state["detection_version"] = ""
                app_state["detection_run_id"] = ""
                app_state["detection_input_size"] = None
                app_state["detection_hyperparameters"] = {}
                return None, f"unavailable: YOLO version {verified_ver} could not be retrieved by version"

            exact_run_id = str(getattr(exact_ver_obj, "run_id", "") or "")
            if exact_run_id != verified_run_id:
                app_state["detection_model"] = None
                app_state["detection_status"] = "identity_mismatch"
                app_state["detection_version"] = ""
                app_state["detection_run_id"] = ""
                app_state["detection_input_size"] = None
                app_state["detection_hyperparameters"] = {}
                return None, f"unavailable: YOLO alias version run ID mismatch ({verified_run_id} vs {exact_run_id})"

            import mlflow.pyfunc
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            exact_model_uri = f"models:/{YOLO_MODEL_NAME}/{verified_ver}"
            model = mlflow.pyfunc.load_model(exact_model_uri)

            det_input_size = None
            det_hparams = {}
            try:
                run_data = client.get_run(verified_run_id).data
                det_hparams = dict(run_data.params)
                if "imgsz" in det_hparams:
                    sz = int(det_hparams["imgsz"])
                    det_input_size = [sz, sz, 3]
            except Exception:
                pass

            app_state["detection_model"] = model
            app_state["detection_status"] = "verified"
            app_state["detection_version"] = verified_ver
            app_state["detection_run_id"] = verified_run_id
            app_state["detection_model_name"] = YOLO_MODEL_NAME
            app_state["detection_alias"] = YOLO_MODEL_ALIAS
            app_state["detection_input_size"] = det_input_size
            app_state["detection_hyperparameters"] = det_hparams
            return model, f"{exact_model_uri} (verified version {verified_ver}, run {verified_run_id})"
        except Exception as exc:
            app_state["detection_model"] = None
            app_state["detection_status"] = "load_failed"
            app_state["detection_version"] = ""
            app_state["detection_run_id"] = ""
            app_state["detection_input_size"] = None
            app_state["detection_hyperparameters"] = {}
            return None, f"unavailable: MLflow load failed for {YOLO_MODEL_NAME} v{verified_ver if 'verified_ver' in locals() else YOLO_MODEL_ALIAS} — {exc}"

    enable_local_fallback = os.getenv("ENABLE_DETECTION_LOCAL_FALLBACK", "false").lower() == "true"
    if enable_local_fallback:
        _yolo_candidates = sorted(MODEL_DIR.rglob("yolo/model_metadata.json"), key=str, reverse=True)
        _yolo_meta_path = _yolo_candidates[0] if _yolo_candidates else None
        local_checkpoint = _yolo_meta_path.parent / "best.pt" if _yolo_meta_path else None
        meta_file = _yolo_meta_path
        if not meta_file or not meta_file.exists():
            app_state["detection_model"] = None
            app_state["detection_status"] = "unavailable"
            app_state["detection_version"] = ""
            app_state["detection_run_id"] = ""
            app_state["detection_input_size"] = None
            app_state["detection_hyperparameters"] = {}
            return None, "unavailable: local checkpoint best.pt exists but model_metadata.json is missing"
        try:
            with open(str(meta_file), "r") as fh:
                meta = json.load(fh)
            if meta.get("architecture") != "yolov8n":
                app_state["detection_model"] = None
                app_state["detection_status"] = "unavailable"
                app_state["detection_version"] = ""
                app_state["detection_run_id"] = ""
                app_state["detection_input_size"] = None
                app_state["detection_hyperparameters"] = {}
                return None, f"unavailable: local YOLO architecture mismatch ({meta.get('architecture')})"
            if local_checkpoint and local_checkpoint.exists():
                from ultralytics import YOLO
                from src.yolo_model_training import YOLOv8BrainScanWrapper
                wrapper = YOLOv8BrainScanWrapper()
                wrapper.model = YOLO(str(local_checkpoint))
                app_state["detection_model"] = wrapper
                app_state["detection_status"] = "local_checkpoint"
                app_state["detection_version"] = str(meta.get("mlflow_registered_version", "") or "")
                app_state["detection_run_id"] = str(meta.get("mlflow_run_id", "") or "")
                app_state["detection_model_name"] = str(meta.get("mlflow_registered_model", "") or YOLO_MODEL_NAME)
                app_state["detection_alias"] = YOLO_MODEL_ALIAS
                app_state["detection_input_size"] = meta.get("input_size")
                app_state["detection_hyperparameters"] = meta.get("hyperparameters", {})
                return wrapper, f"{local_checkpoint} (local checkpoint fallback)"
        except Exception as exc:
            app_state["detection_model"] = None
            app_state["detection_status"] = "load_failed"
            app_state["detection_version"] = ""
            app_state["detection_run_id"] = ""
            app_state["detection_input_size"] = None
            app_state["detection_hyperparameters"] = {}
            return None, f"unavailable: local YOLO load failed — {exc}"

    app_state["detection_model"] = None
    app_state["detection_status"] = "mlflow_unreachable" if not mlflow_reachable else "unavailable"
    app_state["detection_version"] = ""
    app_state["detection_run_id"] = ""
    app_state["detection_input_size"] = None
    app_state["detection_hyperparameters"] = {}
    return None, "unavailable: MLflow is unreachable and local fallback is not enabled"


def refresh_models_if_needed(force: bool = False) -> Dict[str, Any]:
    now = time.time()
    last_check = float(app_state.get("last_refresh_attempt", 0.0))
    if not force and (now - last_check < 30.0):
        return {
            "status": "throttled",
            "classification_loaded": app_state["classification_model"] is not None,
            "detection_loaded": app_state["detection_model"] is not None,
            "classification_source": str(app_state["classification_source"]),
            "detection_source": str(app_state["detection_source"]),
        }

    app_state["last_refresh_attempt"] = now
    app_state["class_names"] = load_class_names()

    cls_attempted = app_state["classification_model"] is None or force
    det_attempted = app_state["detection_model"] is None or force

    cls_refresh_success = None
    cls_refresh_error = None
    if cls_attempted:
        cls_model, cls_source = load_classification_model()
        if cls_model is not None:
            app_state["classification_model"] = cls_model
            app_state["classification_source"] = cls_source
            cls_refresh_success = True
        else:
            cls_refresh_success = False
            cls_refresh_error = cls_source

    det_refresh_success = None
    det_refresh_error = None
    if det_attempted:
        det_model, det_source = load_detection_model()
        if det_model is not None:
            app_state["detection_model"] = det_model
            app_state["detection_source"] = det_source
            det_refresh_success = True
        else:
            det_refresh_success = False
            det_refresh_error = det_source

    if force:
        if cls_refresh_success and det_refresh_success:
            refresh_status = "refreshed"
        elif not cls_refresh_success and not det_refresh_success:
            refresh_status = "refresh_failed"
        elif det_refresh_success and not cls_refresh_success:
            refresh_status = "partial_success_detection_only"
        elif cls_refresh_success and not det_refresh_success:
            refresh_status = "partial_success_classification_only"
        else:
            refresh_status = "partial_refresh_failure"
    else:
        cls_ok = app_state["classification_model"] is not None
        det_ok = app_state["detection_model"] is not None
        refresh_status = "ready" if (cls_ok and det_ok) else "degraded"

    result = {
        "status": refresh_status,
        "classification_loaded": app_state["classification_model"] is not None,
        "detection_loaded": app_state["detection_model"] is not None,
        "classification_status": app_state.get("classification_status", "unavailable"),
        "detection_status": app_state.get("detection_status", "unavailable"),
        "classification_source": str(app_state["classification_source"]),
        "detection_source": str(app_state["detection_source"]),
    }
    if cls_attempted:
        result["classification_refresh_success"] = cls_refresh_success
        if cls_refresh_error:
            result["classification_refresh_error"] = cls_refresh_error
    if det_attempted:
        result["detection_refresh_success"] = det_refresh_success
        if det_refresh_error:
            result["detection_refresh_error"] = det_refresh_error

    return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    app_state["class_names"] = load_class_names()
    cls_model, cls_source = load_classification_model()
    app_state["classification_model"] = cls_model
    app_state["classification_source"] = cls_source

    det_model, det_source = load_detection_model()
    app_state["detection_model"] = det_model
    app_state["detection_source"] = det_source

    yield

    app_state["classification_model"] = None
    app_state["detection_model"] = None


app = FastAPI(
    title="BrainScan V2 Diagnostic API",
    description="Biomedical REST API for Brain Tumor Classification (InceptionV3) and Detection (YOLOv8)",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    service_ready: bool
    classification_loaded: bool
    detection_loaded: bool
    classification_source: str
    detection_source: str
    classes: List[str]
    version: str


class ClassificationResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    model_source: str


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox


class DetectionResponse(BaseModel):
    num_detections: int
    detections: List[DetectionItem]
    annotated_image_base64: Optional[str] = None
    model_source: str


def validate_and_read_image(file: UploadFile, image_bytes: bytes) -> np.ndarray:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be a valid image format (JPEG, PNG, BMP).",
        )

    if len(image_bytes) > 15 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded image exceeds 15 MB limit.",
        )

    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return np.array(pil_img, dtype=np.uint8)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupted or invalid image file: {e}",
        )


def annotate_detections_base64(img_rgb: np.ndarray, detections: List[DetectionItem]) -> str:
    img_pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(img_pil)

    for det in detections:
        box = det.bbox
        color = CLASS_COLORS.get(det.class_name, DEFAULT_COLOR)
        draw.rectangle([box.x1, box.y1, box.x2, box.y2], outline=color, width=3)

        label_text = f"{det.class_name} {det.confidence * 100:.1f}%"
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        except Exception:
            font = ImageFont.load_default()

        tw = draw.textlength(label_text, font=font)
        th = 18
        draw.rectangle([box.x1, max(box.y1 - th, 0), box.x1 + tw + 8, max(box.y1, th)], fill=color)
        draw.text((box.x1 + 4, max(box.y1 - th + 2, 0)), label_text, fill="white", font=font)

    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.get("/ready", tags=["Health"])
def ready():
    cls_loaded = app_state["classification_model"] is not None
    det_loaded = app_state["detection_model"] is not None
    if not cls_loaded or not det_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "ready": False,
                "classification_loaded": cls_loaded,
                "detection_loaded": det_loaded,
                "classification_source": str(app_state["classification_source"]),
                "detection_source": str(app_state["detection_source"]),
            },
        )
    return {
        "ready": True,
        "classification_loaded": True,
        "detection_loaded": True,
        "classification_source": str(app_state["classification_source"]),
        "detection_source": str(app_state["detection_source"]),
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    if app_state["classification_model"] is None or app_state["detection_model"] is None:
        refresh_models_if_needed(force=False)

    cls_loaded = app_state["classification_model"] is not None
    det_loaded = app_state["detection_model"] is not None
    service_ready = cls_loaded and det_loaded
    status_str = "healthy" if service_ready else "degraded"

    return HealthResponse(
        status=status_str,
        service_ready=service_ready,
        classification_loaded=cls_loaded,
        detection_loaded=det_loaded,
        classification_source=str(app_state["classification_source"]),
        detection_source=str(app_state["detection_source"]),
        classes=app_state["class_names"],
        version="2.0.0",
    )


@app.post("/models/reload", tags=["Management"])
def reload_models():
    return refresh_models_if_needed(force=True)


@app.get("/model-info", tags=["Metadata"])
def model_info():
    meta = _read_production_metadata()
    cls_status = app_state.get("classification_status", "unavailable")
    det_status = app_state.get("detection_status", "unavailable")
    cls_verified = (cls_status == "verified")
    det_verified = (det_status == "verified")

    cls_name = app_state.get("classification_model_name") or CLASSIFICATION_MODEL_NAME or (meta.get("mlflow_registered_model", "") if meta else "")
    cls_ver = app_state.get("classification_version", "")
    cls_run = app_state.get("classification_run_id", "")
    cls_arch = meta.get("architecture", "InceptionV3 (GoogLeNet V3)") if meta else "InceptionV3 (GoogLeNet V3)"
    sel_metrics = meta.get("selection_metrics", {}) if (meta and cls_verified) else {}
    test_metrics = meta.get("final_test_metrics", {}) if (meta and cls_verified) else {}

    cls_source_str = str(app_state["classification_source"])
    det_source_str = str(app_state["detection_source"])

    det_name = app_state.get("detection_model_name") or YOLO_MODEL_NAME
    det_ver = app_state.get("detection_version", "")
    det_run = app_state.get("detection_run_id", "")
    det_input_size = app_state.get("detection_input_size")
    det_hparams = app_state.get("detection_hyperparameters", {})

    return {
        "classification": {
            "model_name": cls_name,
            "alias": app_state.get("classification_alias") or CLASSIFICATION_MODEL_ALIAS,
            "registered_version": cls_ver,
            "source_run_id": cls_run,
            "architecture": cls_arch,
            "loaded": app_state["classification_model"] is not None,
            "verification_status": cls_status,
            "verified_metadata": cls_verified,
            "source": cls_source_str,
            "classes": app_state["class_names"],
            "input_shape": [224, 224, 3],
            "scaling": "[-1.0, 1.0] via InceptionV3 preprocess_input",
            "selection_metrics": sel_metrics,
            "test_metrics": test_metrics,
        },
        "detection": {
            "model_name": det_name,
            "alias": app_state.get("detection_alias") or YOLO_MODEL_ALIAS,
            "registered_version": det_ver,
            "source_run_id": det_run,
            "architecture": "yolov8n",
            "loaded": app_state["detection_model"] is not None,
            "verification_status": det_status,
            "verified_metadata": det_verified,
            "source": det_source_str,
            "classes": app_state["class_names"],
            "input_size": det_input_size,
            "hyperparameters": det_hparams,
        },
    }


@app.post("/predict/classification", response_model=ClassificationResponse, tags=["Inference"])
async def predict_classification(file: UploadFile = File(..., description="Brain MRI Image")):
    if app_state["classification_model"] is None:
        refresh_models_if_needed(force=False)
    model = app_state["classification_model"]
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Classification model is not loaded or available from MLflow registry. Use POST /models/reload after model training.",
        )

    image_bytes = await file.read()
    img_rgb = validate_and_read_image(file, image_bytes)

    try:
        resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
        preprocessed = preprocess_input(resized)
        batch = np.expand_dims(preprocessed, axis=0)

        preds = model.predict(batch, verbose=0)
        probs = preds[0]
        predicted_idx = int(np.argmax(probs))

        classes = app_state["class_names"]
        predicted_class = classes[predicted_idx] if predicted_idx < len(classes) else f"class_{predicted_idx}"
        confidence = float(probs[predicted_idx])

        prob_dict = {
            classes[i] if i < len(classes) else f"class_{i}": round(float(probs[i]), 6)
            for i in range(len(probs))
        }

        return ClassificationResponse(
            predicted_class=predicted_class,
            confidence=round(confidence, 6),
            probabilities=prob_dict,
            model_source=str(app_state["classification_source"]),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error during classification: {e}",
        )


@app.post("/predict/detection", response_model=DetectionResponse, tags=["Inference"])
async def predict_detection(
    file: UploadFile = File(..., description="Brain MRI Image"),
    conf_threshold: float = Query(0.25, ge=0.01, le=1.0, description="Detection confidence threshold"),
):
    if app_state["detection_model"] is None:
        refresh_models_if_needed(force=False)
    model = app_state["detection_model"]
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detection model is not loaded or available from MLflow registry. Use POST /models/reload after model training.",
        )

    image_bytes = await file.read()
    img_rgb = validate_and_read_image(file, image_bytes)
    classes = app_state["class_names"]

    try:
        import base64
        import pandas as pd

        b64_encoded = base64.b64encode(image_bytes).decode("utf-8")
        pyfunc_input = pd.DataFrame({"image_base64": [b64_encoded]})

        result_df = model.predict(pyfunc_input, params={"conf": conf_threshold})

        detections: List[DetectionItem] = []
        if isinstance(result_df, pd.DataFrame) and not result_df.empty:
            for _, row in result_df.iterrows():
                row_conf = round(float(row["confidence"]), 6)
                if row_conf < conf_threshold:
                    continue
                cls_id = int(row["class_id"])
                cls_name = str(row["class_name"])
                detections.append(
                    DetectionItem(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=row_conf,
                        bbox=BoundingBox(
                            x1=float(row["x1"]),
                            y1=float(row["y1"]),
                            x2=float(row["x2"]),
                            y2=float(row["y2"]),
                        ),
                    )
                )

        annotated_b64 = annotate_detections_base64(img_rgb, detections)

        return DetectionResponse(
            num_detections=len(detections),
            detections=detections,
            annotated_image_base64=annotated_b64,
            model_source=str(app_state["detection_source"]),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error during detection: {e}",
        )


@app.post("/classify", response_model=ClassificationResponse, include_in_schema=False)
async def legacy_classify(file: UploadFile = File(...)):
    return await predict_classification(file=file)


@app.post("/detect", response_model=DetectionResponse, include_in_schema=False)
async def legacy_detect(
    file: UploadFile = File(...),
    conf_threshold: float = Query(0.25, ge=0.01, le=1.0),
):
    return await predict_detection(file=file, conf_threshold=conf_threshold)
