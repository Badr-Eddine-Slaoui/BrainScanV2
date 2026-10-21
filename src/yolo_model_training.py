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


def log_and_register_yolo_mlflow(
    staged_model_path: str,
    run_name: str,
    run_dir: str,
    experiment_name: str,
    hparams: Dict[str, object],
    test_metrics: Dict[str, float],
    class_names: Dict[int, str],
    registered_model_name: str = "BrainScan_YOLOv8_Detection",
    promote_to_production: bool = False,
    production_alias: str = "production",
    data_yaml_path: Optional[str] = None,
) -> Tuple[str, str, str]:
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id

        mlflow.log_params(hparams)
        for metric_name, val in test_metrics.items():
            mlflow.log_metric(metric_name, val)

        results_csv = os.path.join(run_dir, "results.csv")
        if os.path.exists(results_csv):
            mlflow.log_artifact(results_csv, artifact_path="reports")

        results_png = os.path.join(run_dir, "results.png")
        if os.path.exists(results_png):
            mlflow.log_artifact(results_png, artifact_path="reports")

        cm_png = os.path.join(run_dir, "confusion_matrix.png")
        if os.path.exists(cm_png):
            mlflow.log_artifact(cm_png, artifact_path="reports")

        for _run_f in ["PR_curve.png", "F1_curve.png", "P_curve.png", "R_curve.png", "labels.jpg", "val_batch0_pred.jpg"]:
            _run_f_path = os.path.join(run_dir, _run_f)
            if os.path.exists(_run_f_path):
                mlflow.log_artifact(_run_f_path, artifact_path="reports")

        if os.path.exists(staged_model_path):
            mlflow.log_artifact(staged_model_path, artifact_path="model")

        _meta_staged = os.path.join(os.path.dirname(staged_model_path), "model_metadata.json")
        if os.path.exists(_meta_staged):
            mlflow.log_artifact(_meta_staged, artifact_path="model")

        mlflow.set_tag("architecture", "yolov8n")
        mlflow.set_tag("task", "detect")
        mlflow.set_tag("brainscan_version", "v2")
        mlflow.set_tag("mlflow.note.content", "BrainScan YOLOv8n brain tumor detection model — candidate training run")

        artifacts = {"weights_path": staged_model_path}
        input_schema = Schema([ColSpec("string", "image_base64")])
        output_schema = Schema([
            ColSpec("integer", "class_id"),
            ColSpec("string", "class_name"),
            ColSpec("double", "confidence"),
            ColSpec("double", "x1"),
            ColSpec("double", "y1"),
            ColSpec("double", "x2"),
            ColSpec("double", "y2"),
        ])
        from mlflow.types.schema import ParamSchema, ParamSpec
        params_schema = ParamSchema([ParamSpec("conf", "double", 0.25)])
        model_signature = ModelSignature(inputs=input_schema, outputs=output_schema, params=params_schema)
        sample_b64 = ""
        train_dir = None
        if data_yaml_path and os.path.exists(data_yaml_path):
            train_dir = os.path.join(os.path.dirname(os.path.abspath(data_yaml_path)), "images", "train")

        if train_dir and os.path.exists(train_dir):
            candidates = sorted(glob.glob(os.path.join(train_dir, "*.jpg")) + glob.glob(os.path.join(train_dir, "*.png")))
            if candidates:
                with open(candidates[0], "rb") as f:
                    sample_b64 = base64.b64encode(f.read()).decode("utf-8")
        if not sample_b64:
            raise RuntimeError("Unable to generate YOLO input example: no training image found in prepared training split.")
        sample_input = pd.DataFrame({"image_base64": [sample_b64]})

        logged_info = mlflow.pyfunc.log_model(
            name="yolov8_model",
            python_model=YOLOv8BrainScanWrapper(),
            artifacts=artifacts,
            signature=model_signature,
            input_example=sample_input,
            metadata={
                "task": "detect",
                "architecture": "yolov8n",
                "class_names": class_names,
                "imgsz": hparams.get("imgsz", 244),
            },
        )

        reg_version = mlflow.register_model(
            model_uri=logged_info.model_uri,
            name=registered_model_name,
        )

        if promote_to_production:
            if not test_metrics:
                raise RuntimeError(
                    "Cannot assign production alias: no test metrics were recorded for this run. "
                    "Run evaluation before promoting."
                )
            client = MlflowClient()
            client.set_registered_model_alias(
                name=registered_model_name,
                alias=production_alias,
                version=str(reg_version.version),
            )

        return run_id, registered_model_name, str(reg_version.version)


def promote_yolo_model_to_production(
    version: str,
    registered_model_name: str = "BrainScan_YOLOv8_Detection",
    alias: str = "production",
    tracking_uri: Optional[str] = None,
) -> str:
    target_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    client = MlflowClient(tracking_uri=target_uri)
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=alias,
        version=str(version),
    )
    return str(version)


def pipeline(
    data_yaml_path: Optional[str] = None,
    model_output_dir: Optional[str] = None,
    reports_dir: Optional[str] = None,
    tracking_uri: Optional[str] = None,
    experiment_name: str = "BrainScan-YOLOv8-Detection",
    require_gpu: bool = False,
) -> Dict[str, object]:
    base_dir = Path(__file__).resolve().parent.parent
    if data_yaml_path is None or model_output_dir is None or reports_dir is None:
        from src.notebook_run_utils import get_or_create_notebook_run_tag, get_notebook_artifact_paths
        run_tag = get_or_create_notebook_run_tag(base_dir / "reports", base_dir / "model", base_dir / "data")
        paths = get_notebook_artifact_paths(run_tag, base_dir / "reports", base_dir / "model", base_dir / "data")
        yaml_path = data_yaml_path or str(paths["data_yolo"] / "data.yaml")
        out_dir = model_output_dir or str(paths["model_yolo"])
        rep_dir = reports_dir or str(paths["reports_yolo"])
    else:
        yaml_path = data_yaml_path
        out_dir = model_output_dir
        rep_dir = reports_dir
    os.makedirs(out_dir, exist_ok=True)

    device = check_device(require_gpu=require_gpu)
    data_cfg = load_dataset_config(yaml_path)
    cfg_path = data_cfg.get("path")
    val_rel = data_cfg.get("val", "images/val")
    if cfg_path and not os.path.exists(os.path.join(cfg_path, val_rel)):
        yaml_parent = os.path.dirname(os.path.abspath(yaml_path))
        if os.path.exists(os.path.join(yaml_parent, val_rel)):
            from src.yolo_data_preparation import write_data_yaml
            write_data_yaml(yaml_parent)
            data_cfg = load_dataset_config(yaml_path)

    raw_names = data_cfg.get("names", {})
    if isinstance(raw_names, list):
        class_names = {idx: name for idx, name in enumerate(raw_names)}
    else:
        class_names = {int(k): v for k, v in raw_names.items()}

    active_tracking_uri = setup_mlflow(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        fallback_db_path=f"sqlite:///{os.path.join(out_dir, '..', '..', 'mlflow.db')}",
    )

    run_name = "yolov8n_brainscan_train"
    base_checkpoint = os.path.join(out_dir, "yolov8n.pt")
    if not os.path.exists(base_checkpoint):
        base_checkpoint = "yolov8n.pt"

    _, best_weights, hparams = train_yolo_model(
        model_name=base_checkpoint,
        data_yaml_path=yaml_path,
        project_dir=out_dir,
        run_name=run_name,
        device=device,
        epochs=60,
        batch_size=16,
        img_size=244,
        seed=42,
    )

    test_metrics = evaluate_yolo_test_split(
        best_weights_path=best_weights,
        data_yaml_path=yaml_path,
        project_dir=out_dir,
    )

    staged_path, meta_path = save_and_stage_yolo_artifacts(
        best_weights_path=best_weights,
        model_output_dir=out_dir,
        data_yaml_path=yaml_path,
        class_names=class_names,
        run_name=run_name,
        experiment_name=experiment_name,
        run_id="pending_mlflow_registration",
        hparams=hparams,
    )

    run_id, reg_model_name, reg_version = log_and_register_yolo_mlflow(
        staged_model_path=staged_path,
        run_name=run_name,
        run_dir=os.path.join(out_dir, run_name),
        experiment_name=experiment_name,
        hparams=hparams,
        test_metrics=test_metrics,
        class_names=class_names,
        registered_model_name="BrainScan_YOLOv8_Detection",
        promote_to_production=False,
        production_alias="production",
        data_yaml_path=yaml_path,
    )

    with open(meta_path, "r") as mf:
        meta = json.load(mf)
    meta["mlflow_run_id"] = run_id
    meta["mlflow_registered_model"] = reg_model_name
    meta["mlflow_registered_version"] = reg_version
    with open(meta_path, "w") as mf:
        json.dump(meta, mf, indent=2)

    if not reports_dir:
        raise ValueError("reports_dir is required; no canonical fallback path is allowed.")
    rep_dir = reports_dir
    os.makedirs(rep_dir, exist_ok=True)
    yolo_run_dir = os.path.join(out_dir, run_name)
    if os.path.exists(yolo_run_dir):
        for fname in os.listdir(yolo_run_dir):
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".csv")):
                shutil.copy2(os.path.join(yolo_run_dir, fname), os.path.join(rep_dir, fname))
    test_metrics_path = os.path.join(rep_dir, "yolo_test_metrics.json")
    with open(test_metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    try:
        import mlflow as _mlflow_yolo
        _mlflow_yolo.set_tracking_uri(active_tracking_uri)
        _mlflow_yolo.set_experiment(experiment_name)
        with _mlflow_yolo.start_run(run_id=run_id):
            _mlflow_yolo.log_artifact(test_metrics_path, artifact_path="reports")
    except Exception:
        pass

    return {
        "status": "success",
        "device": device,
        "tracking_uri": active_tracking_uri,
        "run_id": run_id,
        "registered_model_name": reg_model_name,
        "registered_version": reg_version,
        "promote_to_production": False,
        "test_metrics": test_metrics,
        "model_path": staged_path,
        "metadata_path": meta_path,
    }


if __name__ == "__main__":
    pipeline()
