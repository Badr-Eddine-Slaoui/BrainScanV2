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

