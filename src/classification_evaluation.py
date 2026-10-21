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


def select_champion_from_validation(
    val_metrics: Dict[str, Dict[str, float]],
    catalog: Dict[str, Dict[str, str]],
) -> str:
    best_key = max(
        val_metrics.keys(),
        key=lambda k: (
            val_metrics[k]["Macro F1"],
            val_metrics[k]["Tumor Recall"],
            -val_metrics[k]["Loss"],
        ),
    )
    return best_key


def build_validation_comparison_dataframe(
    val_metrics: Dict[str, Dict[str, float]],
    catalog: Dict[str, Dict[str, str]],
    output_csv_path: str,
) -> pd.DataFrame:
    rows = []
    for key, metrics in val_metrics.items():
        info = catalog[key]
        rows.append({
            "Model Key": key,
            "Model Name": info["display_name"],
            "Training Phase": info["phase"],
            "Checkpoint Criterion": info["criterion"],
            "Val Loss": metrics["Loss"],
            "Val Accuracy (%)": metrics["Accuracy"] * 100.0,
            "Val Macro Precision (%)": metrics["Macro Precision"] * 100.0,
            "Val Macro Recall (%)": metrics["Macro Recall"] * 100.0,
            "Val Macro F1-Score (%)": metrics["Macro F1"] * 100.0,
            "Val Weighted F1 (%)": metrics["Weighted F1"] * 100.0,
            "Val Tumor Recall (%)": metrics["Tumor Recall"] * 100.0,
        })
    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["Val Macro F1-Score (%)", "Val Tumor Recall (%)", "Val Loss"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    return df


def plot_champion_confusion_matrix(
    y_true_int: np.ndarray,
    y_pred_int: np.ndarray,
    classes: List[str],
    champion_name: str,
    output_path: str,
) -> str:
    cm = confusion_matrix(y_true_int, y_pred_int)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=False,
        ax=ax,
    )
    ax.set_title(
        f"Champion Model Test Confusion Matrix\n{champion_name}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_all_validation_confusion_matrices(
    val_predictions: Dict[str, np.ndarray],
    y_val_int: np.ndarray,
    classes: List[str],
    catalog: Dict[str, Dict[str, str]],
    output_path: str,
) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes_flat = axes.flatten()

    for idx, (key, y_pred) in enumerate(val_predictions.items()):
        if idx >= 4:
            break
        cm = confusion_matrix(y_val_int, y_pred)
        ax = axes_flat[idx]
        info = catalog[key]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            cbar=False,
            ax=ax,
        )
        ax.set_title(
            f"{info['display_name']}\nVal Accuracy: {accuracy_score(y_val_int, y_pred):.2%}",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.suptitle("Comparative Validation Confusion Matrices — All Four Candidates", fontsize=15, y=0.99)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path

