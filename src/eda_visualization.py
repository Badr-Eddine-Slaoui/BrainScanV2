import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight


def load_processed_data(
    processed_dir: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    X_train = np.load(os.path.join(processed_dir, "X_train.npy"))
    X_val = np.load(os.path.join(processed_dir, "X_val.npy"))
    X_test = np.load(os.path.join(processed_dir, "X_test.npy"))
    y_train = np.load(os.path.join(processed_dir, "y_train.npy"))
    y_val = np.load(os.path.join(processed_dir, "y_val.npy"))
    y_test = np.load(os.path.join(processed_dir, "y_test.npy"))
    classes = list(np.load(os.path.join(processed_dir, "label_classes.npy"), allow_pickle=True))
    return X_train, X_val, X_test, y_train, y_val, y_test, classes


def plot_class_distributions(
    y_train_int: np.ndarray,
    y_val_int: np.ndarray,
    y_test_int: np.ndarray,
    classes: List[str],
    output_path: str,
) -> str:
    split_labels = [y_train_int, y_val_int, y_test_int]
    split_names = ["Train", "Validation", "Test"]
    palette = sns.color_palette("Set2", len(classes))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=False)
    for ax, y_int, split_name in zip(axes, split_labels, split_names):
        counts = np.bincount(y_int, minlength=len(classes))
        bars = ax.bar(classes, counts, color=palette)
        ax.set_title(f"{split_name} Set Distribution", fontsize=13, fontweight="bold")
        ax.set_xlabel("Class")
        ax.set_ylabel("Number of Images")
        ax.tick_params(axis="x", rotation=15)
        for bar, cnt in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                str(cnt),
                ha="center",
                fontweight="bold",
                fontsize=10,
            )

    plt.suptitle("Class Distribution — Train / Validation / Test", fontsize=14, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path

