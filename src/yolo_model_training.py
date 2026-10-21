import base64
import glob
import io
import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import mlflow.pyfunc
from mlflow.models.signature import ModelSignature
from mlflow.tracking import MlflowClient
from mlflow.types.schema import ColSpec, Schema
import numpy as np
import pandas as pd
from PIL import Image
import torch
import yaml


class YOLOv8BrainScanWrapper(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        from ultralytics import YOLO
        self.model = YOLO(context.artifacts["weights_path"])

    def predict(self, context, model_input=None, params=None):
        if model_input is None and context is not None:
            model_input = context
            context = None

        conf = 0.25
        if params and isinstance(params, dict):
            conf = float(params.get("conf", params.get("conf_threshold", 0.25)))

        inference_images = []
        if isinstance(model_input, pd.DataFrame):
            if "image_base64" in model_input.columns:
                for b64_val in model_input["image_base64"]:
                    raw_bytes = base64.b64decode(str(b64_val))
                    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                    inference_images.append(pil_img)
            elif "image_path" in model_input.columns:
                for path_val in model_input["image_path"]:
                    inference_images.append(str(path_val))
            else:
                for val in model_input.values.flatten():
                    if isinstance(val, str) and len(val) > 100:
                        raw_bytes = base64.b64decode(val)
                        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                        inference_images.append(pil_img)
                    else:
                        inference_images.append(val)
        elif isinstance(model_input, (list, tuple)):
            for val in model_input:
                if isinstance(val, str) and len(val) > 200:
                    raw_bytes = base64.b64decode(val)
                    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                    inference_images.append(pil_img)
                else:
                    inference_images.append(val)
        elif isinstance(model_input, Image.Image):
            inference_images.append(model_input)
        elif isinstance(model_input, np.ndarray):
            inference_images.append(model_input)
        elif isinstance(model_input, str):
            inference_images.append(model_input)
        else:
            inference_images.append(model_input)

        if len(inference_images) == 1:
            source = inference_images[0]
        else:
            source = inference_images

        results = self.model.predict(source=source, conf=conf, verbose=False)
        if not isinstance(results, list):
            results = [results]

        rows = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls.item())
                cls_name = result.names.get(cls_id, f"class_{cls_id}")
                coords = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                rows.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(float(box.conf.item()), 6),
                    "x1": coords[0],
                    "y1": coords[1],
                    "x2": coords[2],
                    "y2": coords[3],
                })

        if not rows:
            return pd.DataFrame({
                "class_id": pd.Series(dtype="int32"),
                "class_name": pd.Series(dtype="str"),
                "confidence": pd.Series(dtype="float64"),
                "x1": pd.Series(dtype="float64"),
                "y1": pd.Series(dtype="float64"),
                "x2": pd.Series(dtype="float64"),
                "y2": pd.Series(dtype="float64"),
            })
        df = pd.DataFrame(rows)
        return df.astype({
            "class_id": "int32",
            "class_name": "str",
            "confidence": "float64",
            "x1": "float64",
            "y1": "float64",
            "x2": "float64",
            "y2": "float64",
        })


def check_device(require_gpu: bool = False) -> str:
    if torch.cuda.is_available():
        return "0"
    if require_gpu:
        raise RuntimeError("GPU acceleration is required for YOLOv8 training, but CUDA is unavailable.")
    return "cpu"


def load_dataset_config(yaml_path: str) -> Dict[str, object]:
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"data.yaml not found at {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


def setup_mlflow(
    tracking_uri: Optional[str] = None,
    experiment_name: str = "BrainScan-YOLOv8-Detection",
    fallback_db_path: Optional[str] = None,
) -> str:
    target_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    active_uri = target_uri
    try:
        with urllib.request.urlopen(target_uri, timeout=2):
            mlflow.set_tracking_uri(target_uri)
    except Exception:
        fallback = fallback_db_path or "sqlite:///mlflow.db"
        mlflow.set_tracking_uri(fallback)
        active_uri = fallback

    mlflow.set_experiment(experiment_name)
    return active_uri


def train_yolo_model(
    model_name: str,
    data_yaml_path: str,
    project_dir: str,
    run_name: str,
    device: str,
    epochs: int = 60,
    batch_size: int = 16,
    img_size: int = 244,
    seed: int = 42,
) -> Tuple[object, str, Dict[str, object]]:
    from ultralytics import YOLO

    training_hparams = {
        "model": model_name,
        "data": data_yaml_path,
        "epochs": epochs,
        "patience": 15,
        "batch": batch_size,
        "imgsz": img_size,
        "save_period": 10,
        "device": device,
        "workers": 4,
        "project": project_dir,
        "name": run_name,
        "seed": seed,
        "optimizer": "AdamW",
        "lr0": 5e-4,
        "lrf": 0.01,
        "cos_lr": True,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
    }

    augmentation_hparams = {
        "hsv_h": 0.015,
        "hsv_s": 0.2,
        "hsv_v": 0.2,
        "degrees": 10.0,
        "translate": 0.05,
        "scale": 0.1,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 0.5,
        "mixup": 0.0,
        "copy_paste": 0.0,
    }

    combined_args = {**training_hparams, **augmentation_hparams}
    model = YOLO(model_name)
    results = model.train(**combined_args)
    best_weights = os.path.join(project_dir, run_name, "weights", "best.pt")
    return results, best_weights, combined_args


def evaluate_yolo_test_split(
    best_weights_path: str,
    data_yaml_path: str,
    project_dir: str,
) -> Dict[str, float]:
    from ultralytics import YOLO

    if not os.path.exists(best_weights_path):
        return {}

    test_model = YOLO(best_weights_path)
    test_metrics = test_model.val(
        data=data_yaml_path,
        split="test",
        project=project_dir,
        name="yolov8n_test_eval",
        verbose=False,
    )

    return {
        "test_precision": float(test_metrics.box.mp),
        "test_recall": float(test_metrics.box.mr),
        "test_map50": float(test_metrics.box.map50),
        "test_map50_95": float(test_metrics.box.map),
    }


def save_and_stage_yolo_artifacts(
    best_weights_path: str,
    model_output_dir: str,
    data_yaml_path: str,
    class_names: Dict[int, str],
    run_name: str,
    experiment_name: str,
    run_id: str,
    hparams: Dict[str, object],
) -> Tuple[str, str]:
    os.makedirs(model_output_dir, exist_ok=True)
    staged_best = os.path.join(model_output_dir, "best.pt")

    if os.path.exists(best_weights_path):
        shutil.copy2(best_weights_path, staged_best)

    metadata = {
        "model_name": "YOLOv8n-BrainTumor-Detection",
        "architecture": "yolov8n",
        "framework": "ultralytics",
        "task": "detect",
        "input_size": [int(hparams.get("imgsz", 244)), int(hparams.get("imgsz", 244)), 3],
        "num_classes": len(class_names),
        "class_names": class_names,
        "class_mapping": class_names,
        "data_yaml_path": data_yaml_path,
        "best_checkpoint_path": staged_best,
        "training_run_name": run_name,
        "mlflow_experiment": experiment_name,
        "mlflow_run_id": run_id,
        "hyperparameters": {
            "epochs": int(hparams.get("epochs", 60)),
            "batch_size": int(hparams.get("batch", 16)),
            "imgsz": int(hparams.get("imgsz", 244)),
            "optimizer": str(hparams.get("optimizer", "AdamW")),
            "seed": int(hparams.get("seed", 42)),
        },
    }

    metadata_path = os.path.join(model_output_dir, "model_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return staged_best, metadata_path

