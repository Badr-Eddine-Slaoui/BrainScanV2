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


def generate_sample_gallery(
    dataset_dir: str,
    classes: List[str],
    output_path: str,
    n_samples: int = 4,
) -> Optional[str]:
    if not os.path.exists(dataset_dir):
        return None

    fig, axes = plt.subplots(len(classes), n_samples, figsize=(n_samples * 3, len(classes) * 3))
    has_samples = False

    for row, cls_name in enumerate(classes):
        images_dir = os.path.join(dataset_dir, cls_name, "images")
        if not os.path.isdir(images_dir):
            images_dir = os.path.join(dataset_dir, cls_name)
        if not os.path.isdir(images_dir):
            continue

        all_files = [
            f for f in os.listdir(images_dir)
            if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
        if not all_files:
            continue

        has_samples = True
        sample_files = random.sample(all_files, min(n_samples, len(all_files)))

        for col, fname in enumerate(sample_files):
            img = cv2.imread(os.path.join(images_dir, fname))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            ax = axes[row, col] if len(classes) > 1 else axes[col]
            ax.imshow(img)
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(
                    cls_name,
                    fontsize=12,
                    fontweight="bold",
                    rotation=0,
                    labelpad=60,
                    va="center",
                )

    if not has_samples:
        plt.close(fig)
        return None

    plt.suptitle("MRI Sample Gallery by Tumour Class", fontsize=14)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def check_annotation_pairing(
    dataset_dir: str,
    classes: List[str],
) -> Dict[str, object]:
    total_images = 0
    total_annotated = 0
    class_stats: Dict[str, Dict[str, int]] = {}

    if not os.path.exists(dataset_dir):
        return {
            "total_images": 0,
            "total_annotated": 0,
            "annotation_coverage_pct": 0.0,
            "class_stats": {},
        }

    for cls_name in classes:
        cls_dir = os.path.join(dataset_dir, cls_name)
        images_dir = os.path.join(cls_dir, "images")
        labels_dir = os.path.join(cls_dir, "labels")

        if not os.path.isdir(images_dir):
            images_dir = cls_dir

        img_files = (
            [
                os.path.splitext(f)[0]
                for f in os.listdir(images_dir)
                if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            ]
            if os.path.isdir(images_dir)
            else []
        )

        lbl_files = (
            [
                os.path.splitext(f)[0]
                for f in os.listdir(labels_dir)
                if f.endswith(".txt")
            ]
            if os.path.isdir(labels_dir)
            else []
        )

        paired = set(img_files) & set(lbl_files)
        missing = set(img_files) - set(lbl_files)
        orphan = set(lbl_files) - set(img_files)

        total_images += len(img_files)
        total_annotated += len(paired)

        class_stats[cls_name] = {
            "images": len(img_files),
            "annotated": len(paired),
            "missing_labels": len(missing),
            "orphan_labels": len(orphan),
        }

    coverage = (100.0 * total_annotated / total_images) if total_images > 0 else 0.0
    return {
        "total_images": total_images,
        "total_annotated": total_annotated,
        "annotation_coverage_pct": round(coverage, 2),
        "class_stats": class_stats,
    }


def compute_and_save_class_weights(
    y_train_int: np.ndarray,
    classes: List[str],
    output_path: str,
) -> Dict[str, float]:
    counts = np.bincount(y_train_int)
    imbalance_ratio = float(counts.max() / counts.min()) if counts.min() > 0 else 1.0

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(classes)),
        y=y_train_int,
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, weights)

    weights_dict = {classes[i]: float(weights[i]) for i in range(len(classes))}
    weights_dict["__imbalance_ratio__"] = round(imbalance_ratio, 4)
    return weights_dict


def plot_pixel_intensities(
    X_train: np.ndarray,
    y_train_int: np.ndarray,
    classes: List[str],
    output_path: str,
) -> str:
    fig, axes = plt.subplots(1, len(classes), figsize=(18, 4), sharey=True)
    palette = sns.color_palette("Set1", len(classes))

    for i, cls_name in enumerate(classes):
        cls_pixels = X_train[y_train_int == i].flatten()
        sample_pixels = cls_pixels[::100]
        ax = axes[i] if len(classes) > 1 else axes
        ax.hist(
            sample_pixels,
            bins=60,
            color=palette[i],
            edgecolor="none",
            density=True,
            alpha=0.8,
        )
        ax.set_title(cls_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Pixel Value (preprocessed)")
        if i == 0:
            ax.set_ylabel("Density")
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)

    plt.suptitle("Pixel Intensity Distribution per Class (InceptionV3 preprocessed)", fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def pipeline(
    processed_dir: Optional[str] = None,
    dataset_dir: Optional[str] = None,
    reports_dir: Optional[str] = None,
) -> Dict[str, object]:
    base_dir = Path(__file__).resolve().parent.parent
    if processed_dir is None or reports_dir is None:
        from src.notebook_run_utils import get_or_create_notebook_run_tag, get_notebook_artifact_paths
        run_tag = get_or_create_notebook_run_tag(base_dir / "reports", base_dir / "model", base_dir / "data")
        paths = get_notebook_artifact_paths(run_tag, base_dir / "reports", base_dir / "model", base_dir / "data")
        proc_dir = processed_dir or str(paths["data_processed"])
        rep_dir = reports_dir or str(paths["reports_classifier"])
    else:
        proc_dir = processed_dir
        rep_dir = reports_dir
    data_dir = dataset_dir or str(base_dir / "data" / "Train")

    os.makedirs(rep_dir, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test, classes = load_processed_data(proc_dir)

    y_train_int = np.argmax(y_train, axis=1)
    y_val_int = np.argmax(y_val, axis=1)
    y_test_int = np.argmax(y_test, axis=1)

    dist_plot_path = os.path.join(rep_dir, "class_distribution.png")
    plot_class_distributions(y_train_int, y_val_int, y_test_int, classes, dist_plot_path)

    sample_plot_path = os.path.join(rep_dir, "sample_images.png")
    gallery_result = generate_sample_gallery(data_dir, classes, sample_plot_path)

    pairing_stats = check_annotation_pairing(data_dir, classes)

    weights_file = os.path.join(proc_dir, "class_weights.npy")
    class_weights = compute_and_save_class_weights(y_train_int, classes, weights_file)

    pixel_plot_path = os.path.join(rep_dir, "pixel_intensity_distribution.png")
    plot_pixel_intensities(X_train, y_train_int, classes, pixel_plot_path)

    return {
        "status": "success",
        "classes": classes,
        "sample_counts": {
            "train": int(len(y_train_int)),
            "val": int(len(y_val_int)),
            "test": int(len(y_test_int)),
        },
        "class_weights": class_weights,
        "pairing_stats": pairing_stats,
        "report_plots": {
            "class_distribution": dist_plot_path,
            "sample_gallery": gallery_result,
            "pixel_intensities": pixel_plot_path,
        },
    }


if __name__ == "__main__":
    pipeline()
