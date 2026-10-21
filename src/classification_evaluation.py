import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import tensorflow as tf


def configure_gpu(require_gpu: bool = False) -> List[str]:
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass
        return [gpu.name for gpu in gpus]
    if require_gpu:
        raise RuntimeError("GPU acceleration is required for classification evaluation, but no GPU was detected.")
    return []


def load_split_data(
    processed_dir: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    X_val = np.load(os.path.join(processed_dir, "X_val.npy"))
    y_val = np.load(os.path.join(processed_dir, "y_val.npy"))
    X_test = np.load(os.path.join(processed_dir, "X_test.npy"))
    y_test = np.load(os.path.join(processed_dir, "y_test.npy"))
    classes = list(np.load(os.path.join(processed_dir, "label_classes.npy"), allow_pickle=True))
    return X_val, y_val, X_test, y_test, classes


def load_test_data(processed_dir: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    X_test = np.load(os.path.join(processed_dir, "X_test.npy"))
    y_test = np.load(os.path.join(processed_dir, "y_test.npy"))
    classes = list(np.load(os.path.join(processed_dir, "label_classes.npy"), allow_pickle=True))
    return X_test, y_test, classes


def get_model_catalog(model_dir: str) -> Dict[str, Dict[str, str]]:
    return {
        "FE_BestLoss": {
            "display_name": "InceptionV3 FE (Best Val Loss)",
            "path": os.path.join(model_dir, "brainscan_inceptionv3_best.keras"),
            "phase": "Feature Extraction",
            "criterion": "Min Validation Loss",
            "mlflow_name": "BrainScan_InceptionV3_FeatureExtraction_BestLoss",
        },
        "FE_BestAcc": {
            "display_name": "InceptionV3 FE (Best Val Accuracy)",
            "path": os.path.join(model_dir, "brainscan_inceptionv3_best_accuracy.keras"),
            "phase": "Feature Extraction",
            "criterion": "Max Validation Accuracy",
            "mlflow_name": "BrainScan_InceptionV3_FeatureExtraction_BestAccuracy",
        },
        "FT_BestLoss": {
            "display_name": "InceptionV3 FT (Best Val Loss)",
            "path": os.path.join(model_dir, "brainscan_inceptionv3_best_finetuned.keras"),
            "phase": "Fine-Tuning",
            "criterion": "Min Validation Loss",
            "mlflow_name": "BrainScan_InceptionV3_FineTuning_BestLoss",
        },
        "FT_BestAcc": {
            "display_name": "InceptionV3 FT (Best Val Accuracy)",
            "path": os.path.join(model_dir, "brainscan_inceptionv3_best_finetuned_accuracy.keras"),
            "phase": "Fine-Tuning",
            "criterion": "Max Validation Accuracy",
            "mlflow_name": "BrainScan_InceptionV3_FineTuning_BestAccuracy",
        },
    }


def _compute_metrics(
    y_true_int: np.ndarray,
    y_pred_int: np.ndarray,
    y_loss: float,
    y_acc: float,
    classes: List[str],
) -> Dict[str, float]:
    tumor_indices = [i for i, c in enumerate(classes) if c != "No Tumor"]
    y_true_binary = [1 if y in tumor_indices else 0 for y in y_true_int]
    y_pred_binary = [1 if p in tumor_indices else 0 for p in y_pred_int]

    return {
        "Loss": float(y_loss),
        "Accuracy": float(accuracy_score(y_true_int, y_pred_int)),
        "Macro Precision": float(precision_score(y_true_int, y_pred_int, average="macro", zero_division=0)),
        "Macro Recall": float(recall_score(y_true_int, y_pred_int, average="macro", zero_division=0)),
        "Macro F1": float(f1_score(y_true_int, y_pred_int, average="macro", zero_division=0)),
        "Weighted F1": float(f1_score(y_true_int, y_pred_int, average="weighted", zero_division=0)),
        "Tumor Recall": float(recall_score(y_true_binary, y_pred_binary, zero_division=0)),
    }


def evaluate_all_candidates_on_validation(
    catalog: Dict[str, Dict[str, str]],
    X_val: np.ndarray,
    y_val: np.ndarray,
    classes: List[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
    y_true_int = np.argmax(y_val, axis=1)
    val_predictions: Dict[str, np.ndarray] = {}
    val_metrics: Dict[str, Dict[str, float]] = {}

    for key, info in catalog.items():
        model_path = info["path"]
        if not os.path.exists(model_path):
            continue
        model = tf.keras.models.load_model(model_path)
        val_loss, val_acc = model.evaluate(X_val, y_val, batch_size=32, verbose=0)
        y_prob = model.predict(X_val, batch_size=32, verbose=0)
        y_pred_int = np.argmax(y_prob, axis=1)
        val_predictions[key] = y_pred_int
        val_metrics[key] = _compute_metrics(y_true_int, y_pred_int, val_loss, val_acc, classes)

    return val_predictions, val_metrics


def evaluate_single_candidate_on_test(
    champion_key: str,
    catalog: Dict[str, Dict[str, str]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: List[str],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    model_path = catalog[champion_key]["path"]
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Champion checkpoint not found: {model_path}")
    model = tf.keras.models.load_model(model_path)
    y_true_int = np.argmax(y_test, axis=1)
    test_loss, test_acc = model.evaluate(X_test, y_test, batch_size=32, verbose=0)
    y_prob = model.predict(X_test, batch_size=32, verbose=0)
    y_pred_int = np.argmax(y_prob, axis=1)
    test_metrics = _compute_metrics(y_true_int, y_pred_int, test_loss, test_acc, classes)
    return y_true_int, y_pred_int, test_metrics

