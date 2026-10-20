import hashlib
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.utils import image_dataset_from_directory

VALID_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp"}
TARGET_IMAGE_SIZE: Tuple[int, int] = (224, 224)
BATCH_SIZE: int = 32
RANDOM_SEED: int = 42

TRAIN_SPLIT_RATIO: float = 0.70
VAL_SPLIT_RATIO: float = 0.18
TEST_SPLIT_RATIO: float = 0.12


def discover_class_names(train_dir: str, val_dir: Optional[str] = None) -> List[str]:
    discovered = []
    for source in [train_dir, val_dir]:
        if source and os.path.exists(source):
            for d in os.listdir(source):
                full_path = os.path.join(source, d)
                if os.path.isdir(full_path) and not d.startswith("."):
                    discovered.append(d)
    return sorted(list(set(discovered)))


def verify_image_records(
    source_dirs: List[str],
    class_names: List[str],
    valid_extensions: Set[str] = VALID_EXTENSIONS,
) -> Tuple[List[Dict[str, str]], int]:
    verified_records: List[Dict[str, str]] = []
    corrupted_count: int = 0

    for source_root in source_dirs:
        if not source_root or not os.path.exists(source_root):
            continue
        for class_name in class_names:
            class_dir = os.path.join(source_root, class_name)
            images_dir = os.path.join(class_dir, "images")
            scan_dir = images_dir if os.path.exists(images_dir) else class_dir
            for root, _, files in os.walk(scan_dir):
                for file_name in files:
                    ext = os.path.splitext(file_name)[1].lower()
                    if ext not in valid_extensions:
                        continue
                    file_path = os.path.join(root, file_name)
                    try:
                        with Image.open(file_path) as img:
                            img.verify()
                        verified_records.append({
                            "file_path": file_path,
                            "class_name": class_name,
                        })
                    except Exception:
                        corrupted_count += 1

    return verified_records, corrupted_count


def deduplicate_records(
    records: List[Dict[str, str]]
) -> Tuple[List[Dict[str, str]], List[Tuple[Dict[str, str], Dict[str, str]]]]:
    seen_hashes: Dict[str, Dict[str, str]] = {}
    deduplicated: List[Dict[str, str]] = []
    duplicate_pairs: List[Tuple[Dict[str, str], Dict[str, str]]] = []

    for record in records:
        with open(record["file_path"], "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()

        if file_hash in seen_hashes:
            duplicate_pairs.append((seen_hashes[file_hash], record))
        else:
            seen_hashes[file_hash] = record
            deduplicated.append(record)

    return deduplicated, duplicate_pairs


def split_records_stratified(
    records: List[Dict[str, str]],
    train_ratio: float = TRAIN_SPLIT_RATIO,
    val_ratio: float = VAL_SPLIT_RATIO,
    test_ratio: float = TEST_SPLIT_RATIO,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Tuple[List[str], List[str]]]:
    all_paths = [r["file_path"] for r in records]
    all_labels = [r["class_name"] for r in records]

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        all_paths,
        all_labels,
        train_size=train_ratio,
        stratify=all_labels,
        random_state=random_state,
    )

    val_relative_ratio = val_ratio / (val_ratio + test_ratio)

    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        train_size=val_relative_ratio,
        stratify=temp_labels,
        random_state=random_state,
    )

    return {
        "train": (train_paths, train_labels),
        "val": (val_paths, val_labels),
        "test": (test_paths, test_labels),
    }


def apply_blur(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (5, 5), 0)


def apply_noise(image: np.ndarray) -> np.ndarray:
    noise = np.random.normal(0, 15, image.shape).astype(np.float32)
    noisy_img = np.clip(image.astype(np.float32) + noise, 0, 255)
    return noisy_img.astype(np.uint8)


def apply_flip(image: np.ndarray, flip_mode: int = 1) -> np.ndarray:
    return cv2.flip(image, flip_mode)


def stage_splits_with_augmentation(
    splits: Dict[str, Tuple[List[str], List[str]]],
    class_names: List[str],
    staging_dir: str,
) -> Dict[str, Dict[str, int]]:
    if os.path.exists(staging_dir):
        shutil.rmtree(staging_dir)

    for split in ["train", "val", "test"]:
        for c in class_names:
            os.makedirs(os.path.join(staging_dir, split, c), exist_ok=True)

    val_paths, val_labels = splits["val"]
    for path, label in zip(val_paths, val_labels):
        dest = os.path.join(staging_dir, "val", label, os.path.basename(path))
        shutil.copy(path, dest)

    test_paths, test_labels = splits["test"]
    for path, label in zip(test_paths, test_labels):
        dest = os.path.join(staging_dir, "test", label, os.path.basename(path))
        shutil.copy(path, dest)

    train_paths, train_labels = splits["train"]
    max_class_count = max([train_labels.count(c) for c in class_names])

    for path, label in zip(train_paths, train_labels):
        dest = os.path.join(staging_dir, "train", label, os.path.basename(path))
        shutil.copy(path, dest)

    for c in class_names:
        c_train_paths = [p for p, l in zip(train_paths, train_labels) if l == c]
        current_count = len(c_train_paths)
        needed = max_class_count - current_count
        idx = 0
        aug_idx = 0
        while aug_idx < needed:
            src = c_train_paths[idx % len(c_train_paths)]
            img = cv2.imread(src)
            if img is not None:
                if aug_idx % 3 == 0:
                    aug_img = apply_blur(img)
                    tag = "blur"
                elif aug_idx % 3 == 1:
                    aug_img = apply_noise(img)
                    tag = "noise"
                else:
                    aug_img = apply_flip(img, flip_mode=1)
                    tag = "flip"
                aug_name = f"aug_{tag}_{aug_idx}_{os.path.basename(src)}"
                cv2.imwrite(os.path.join(staging_dir, "train", c, aug_name), aug_img)
                aug_idx += 1
            idx += 1

    counts: Dict[str, Dict[str, int]] = {}
    for split in ["train", "val", "test"]:
        counts[split] = {}
        for c in class_names:
            p = os.path.join(staging_dir, split, c)
            counts[split][c] = len(os.listdir(p)) if os.path.exists(p) else 0

    return counts


def load_dataset_splits(
    staging_dir: str,
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
    random_seed: int = RANDOM_SEED,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, List[str]]:
    train_ds = image_dataset_from_directory(
        directory=os.path.join(staging_dir, "train"),
        image_size=target_size,
        batch_size=batch_size,
        shuffle=True,
        seed=random_seed,
        label_mode="categorical",
    )
    val_ds = image_dataset_from_directory(
        directory=os.path.join(staging_dir, "val"),
        image_size=target_size,
        batch_size=batch_size,
        shuffle=False,
        label_mode="categorical",
    )
    test_ds = image_dataset_from_directory(
        directory=os.path.join(staging_dir, "test"),
        image_size=target_size,
        batch_size=batch_size,
        shuffle=False,
        label_mode="categorical",
    )
    return train_ds, val_ds, test_ds, train_ds.class_names


def normalize_datasets(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    norm_fn = lambda x, y: (preprocess_input(x), y)
    train_norm = train_ds.map(norm_fn, num_parallel_calls=tf.data.AUTOTUNE)
    val_norm = val_ds.map(norm_fn, num_parallel_calls=tf.data.AUTOTUNE)
    test_norm = test_ds.map(norm_fn, num_parallel_calls=tf.data.AUTOTUNE)
    return train_norm, val_norm, test_norm


def dataset_to_numpy(dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    images_list = []
    labels_list = []
    for img_batch, lbl_batch in dataset:
        images_list.append(img_batch.numpy())
        labels_list.append(lbl_batch.numpy())
    return (
        np.concatenate(images_list, axis=0).astype(np.float32),
        np.concatenate(labels_list, axis=0).astype(np.float32),
    )


def save_processed_artifacts(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    processed_dir: str,
) -> Dict[str, str]:
    os.makedirs(processed_dir, exist_ok=True)

    y_train_int = np.argmax(y_train, axis=1)
    computed_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train_int),
        y=y_train_int,
    )

    artifact_paths = {
        "X_train": os.path.join(processed_dir, "X_train.npy"),
        "y_train": os.path.join(processed_dir, "y_train.npy"),
        "X_val": os.path.join(processed_dir, "X_val.npy"),
        "y_val": os.path.join(processed_dir, "y_val.npy"),
        "X_test": os.path.join(processed_dir, "X_test.npy"),
        "y_test": os.path.join(processed_dir, "y_test.npy"),
        "label_classes": os.path.join(processed_dir, "label_classes.npy"),
        "class_weights": os.path.join(processed_dir, "class_weights.npy"),
    }

    np.save(artifact_paths["X_train"], X_train)
    np.save(artifact_paths["y_train"], y_train)
    np.save(artifact_paths["X_val"], X_val)
    np.save(artifact_paths["y_val"], y_val)
    np.save(artifact_paths["X_test"], X_test)
    np.save(artifact_paths["y_test"], y_test)
    np.save(artifact_paths["label_classes"], np.array(class_names))
    np.save(artifact_paths["class_weights"], computed_weights)

    return artifact_paths


def pipeline(
    train_source_dir: Optional[str] = None,
    val_source_dir: Optional[str] = None,
    staging_dir: Optional[str] = None,
    processed_dir: Optional[str] = None,
    reports_dir: Optional[str] = None,
) -> Dict[str, object]:
    base_dir = Path(__file__).resolve().parent.parent
    if processed_dir is None or staging_dir is None or reports_dir is None:
        from src.notebook_run_utils import get_or_create_notebook_run_tag, get_notebook_artifact_paths
        run_tag = get_or_create_notebook_run_tag(base_dir / "reports", base_dir / "model", base_dir / "data")
        paths = get_notebook_artifact_paths(run_tag, base_dir / "reports", base_dir / "model", base_dir / "data")
        proc_dir = processed_dir or str(paths["data_processed"])
        stage_dir = staging_dir or str(paths["data_classifier"] / "staged_splits")
        rep_dir = reports_dir or str(paths["reports_classifier"])
    else:
        proc_dir = processed_dir
        stage_dir = staging_dir
        rep_dir = reports_dir
    train_src = train_source_dir or str(base_dir / "data" / "Train")
    val_src = val_source_dir or str(base_dir / "data" / "Val")

    os.makedirs(proc_dir, exist_ok=True)
    os.makedirs(rep_dir, exist_ok=True)

    class_names = discover_class_names(train_src, val_src)
    if not class_names:
        raise RuntimeError(f"No classes discovered in {train_src} or {val_src}")

    verified_records, corrupted_count = verify_image_records(
        source_dirs=[train_src, val_src],
        class_names=class_names,
    )
    if not verified_records:
        raise RuntimeError(f"No valid image records verified from {train_src}")

    dedup_records, duplicate_pairs = deduplicate_records(verified_records)

    splits = split_records_stratified(dedup_records)

    staged_counts = stage_splits_with_augmentation(
        splits=splits,
        class_names=class_names,
        staging_dir=stage_dir,
    )

    train_ds, val_ds, test_ds, inferred_classes = load_dataset_splits(
        staging_dir=stage_dir,
    )

    train_norm, val_norm, test_norm = normalize_datasets(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
    )

    X_train, y_train = dataset_to_numpy(train_norm)
    X_val, y_val = dataset_to_numpy(val_norm)
    X_test, y_test = dataset_to_numpy(test_norm)

    artifact_paths = save_processed_artifacts(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        class_names=inferred_classes,
        processed_dir=proc_dir,
    )

    return {
        "status": "success",
        "class_names": inferred_classes,
        "verified_count": len(verified_records),
        "corrupted_count": corrupted_count,
        "deduplicated_count": len(dedup_records),
        "duplicates_removed": len(duplicate_pairs),
        "staged_counts": staged_counts,
        "tensors": {
            "train_samples": int(X_train.shape[0]),
            "val_samples": int(X_val.shape[0]),
            "test_samples": int(X_test.shape[0]),
            "image_shape": list(X_train.shape[1:]),
        },
        "artifact_paths": artifact_paths,
    }


if __name__ == "__main__":
    pipeline()
