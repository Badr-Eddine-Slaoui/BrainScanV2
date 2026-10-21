import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

CLASS_NAMES: List[str] = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}
VALID_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp"}

TRAIN_SPLIT_RATIO: float = 0.70
VAL_SPLIT_RATIO: float = 0.15
TEST_SPLIT_RATIO: float = 0.15
RANDOM_SEED: int = 42


def parse_and_validate_yolo_annotation(label_path: str) -> Tuple[bool, List[Tuple[int, float, float, float, float]], List[str]]:
    boxes = []
    errors = []
    if not os.path.exists(label_path):
        return True, boxes, errors

    with open(label_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    is_valid = True
    for line_idx, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            is_valid = False
            errors.append(f"Line {line_idx}: expected 5 elements, got {len(parts)}")
            continue

        try:
            cls_id = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            is_valid = False
            errors.append(f"Line {line_idx}: parsing numeric values failed")
            continue

        if cls_id not in ID_TO_CLASS:
            is_valid = False
            errors.append(f"Line {line_idx}: unknown class id {cls_id}")
            continue

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
            is_valid = False
            errors.append(f"Line {line_idx}: coordinates out of normalized range [0, 1]")
            continue

        boxes.append((cls_id, xc, yc, w, h))

    return is_valid, boxes, errors


def match_image_and_label_records(
    source_dirs: List[Tuple[str, str]],
    class_names: List[str] = CLASS_NAMES,
    valid_exts: Set[str] = VALID_EXTENSIONS,
) -> Tuple[List[Dict[str, object]], List[Dict[str, str]]]:
    matched_records = []
    unmatched_records = []

    for split_tag, root_dir in source_dirs:
        if not os.path.exists(root_dir):
            continue

        for cls_name in class_names:
            cls_dir = os.path.join(root_dir, cls_name)
            img_dir = os.path.join(cls_dir, "images")
            lbl_dir = os.path.join(cls_dir, "labels")

            if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
                continue

            img_map = {}
            for f in os.listdir(img_dir):
                ext = os.path.splitext(f)[1].lower()
                if ext in valid_exts:
                    base = os.path.splitext(f)[0]
                    img_map[base] = os.path.join(img_dir, f)

            lbl_map = {}
            for f in os.listdir(lbl_dir):
                if f.endswith(".txt"):
                    base = os.path.splitext(f)[0]
                    lbl_map[base] = os.path.join(lbl_dir, f)

            common_bases = sorted(list(set(img_map.keys()) & set(lbl_map.keys())))
            for base in common_bases:
                matched_records.append({
                    "split_source": split_tag,
                    "class_name": cls_name,
                    "basename": base,
                    "image_path": img_map[base],
                    "label_path": lbl_map[base],
                })

            for missing_base in set(img_map.keys()) - set(lbl_map.keys()):
                unmatched_records.append({
                    "class_name": cls_name,
                    "basename": missing_base,
                    "type": "missing_label",
                    "path": img_map[missing_base],
                })

            for orphan_base in set(lbl_map.keys()) - set(img_map.keys()):
                unmatched_records.append({
                    "class_name": cls_name,
                    "basename": orphan_base,
                    "type": "orphan_label",
                    "path": lbl_map[orphan_base],
                })

    return matched_records, unmatched_records


def split_dataset_proportional(
    records: List[Dict[str, object]],
    class_names: List[str] = CLASS_NAMES,
    train_ratio: float = TRAIN_SPLIT_RATIO,
    val_ratio: float = VAL_SPLIT_RATIO,
    seed: int = RANDOM_SEED,
) -> Dict[str, List[Dict[str, object]]]:
    random.seed(seed)
    pairs_by_class: Dict[str, List[Dict[str, object]]] = {c: [] for c in class_names}
    for r in records:
        pairs_by_class[str(r["class_name"])].append(r)

    splits: Dict[str, List[Dict[str, object]]] = {"train": [], "val": [], "test": []}
    for cls_name, items in pairs_by_class.items():
        shuffled = list(items)
        random.shuffle(shuffled)

        n_total = len(shuffled)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        splits["train"].extend(shuffled[:n_train])
        splits["val"].extend(shuffled[n_train:n_train + n_val])
        splits["test"].extend(shuffled[n_train + n_val:])

    return splits


def stage_yolo_files(
    splits: Dict[str, List[Dict[str, object]]],
    dest_yolo_dir: str,
) -> Dict[str, int]:
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(dest_yolo_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dest_yolo_dir, "labels", split), exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    for split, record_list in splits.items():
        img_dest = os.path.join(dest_yolo_dir, "images", split)
        lbl_dest = os.path.join(dest_yolo_dir, "labels", split)

        for item in record_list:
            src_img = str(item["image_path"])
            src_lbl = str(item["label_path"])
            cls_name = str(item["class_name"])
            base = str(item["basename"])
            ext = os.path.splitext(src_img)[1].lower()

            new_base = f"{cls_name}_{base}"
            shutil.copy2(src_img, os.path.join(img_dest, new_base + ext))
            shutil.copy2(src_lbl, os.path.join(lbl_dest, new_base + ".txt"))
            counts[split] += 1

    return counts


def audit_staged_yolo_dataset(dest_yolo_dir: str) -> Dict[str, object]:
    audit_results: Dict[str, object] = {}
    total_boxes = 0

    for split in ["train", "val", "test"]:
        img_dir = os.path.join(dest_yolo_dir, "images", split)
        lbl_dir = os.path.join(dest_yolo_dir, "labels", split)

        img_files = sorted(os.listdir(img_dir)) if os.path.isdir(img_dir) else []
        lbl_files = sorted(os.listdir(lbl_dir)) if os.path.isdir(lbl_dir) else []

        img_bases = {os.path.splitext(f)[0] for f in img_files}
        lbl_bases = {os.path.splitext(f)[0] for f in lbl_files}

        split_boxes = 0
        box_counts_by_class = {cid: 0 for cid in ID_TO_CLASS}

        for lf in lbl_files:
            with open(os.path.join(lbl_dir, lf), "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cid = int(parts[0])
                        if cid in box_counts_by_class:
                            box_counts_by_class[cid] += 1
                            split_boxes += 1
                            total_boxes += 1

        audit_results[split] = {
            "image_count": len(img_files),
            "label_count": len(lbl_files),
            "missing_labels": len(img_bases - lbl_bases),
            "orphan_labels": len(lbl_bases - img_bases),
            "total_boxes": split_boxes,
            "class_box_distribution": {
                ID_TO_CLASS[cid]: box_counts_by_class[cid] for cid in box_counts_by_class
            },
        }

    audit_results["overall_boxes"] = total_boxes
    return audit_results


def write_data_yaml(dest_yolo_dir: str, class_names: List[str] = CLASS_NAMES) -> str:
    yaml_path = os.path.join(dest_yolo_dir, "data.yaml")
    abs_dir = os.path.abspath(dest_yolo_dir)

    names_block = "\n".join([f"  {idx}: {name}" for idx, name in enumerate(class_names)])
    content = f"path: {abs_dir}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnc: {len(class_names)}\n\nnames:\n{names_block}\n"

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)

    return yaml_path


def pipeline(
    train_source_dir: Optional[str] = None,
    val_source_dir: Optional[str] = None,
    dest_yolo_dir: Optional[str] = None,
) -> Dict[str, object]:
    base_dir = Path(__file__).resolve().parent.parent
    if dest_yolo_dir is None:
        from src.notebook_run_utils import get_or_create_notebook_run_tag, get_notebook_artifact_paths
        run_tag = get_or_create_notebook_run_tag(base_dir / "reports", base_dir / "model", base_dir / "data")
        paths = get_notebook_artifact_paths(run_tag, base_dir / "reports", base_dir / "model", base_dir / "data")
        yolo_dest = str(paths["data_yolo"])
    else:
        yolo_dest = dest_yolo_dir
    train_src = train_source_dir or str(base_dir / "data" / "Train")
    val_src = val_source_dir or str(base_dir / "data" / "Val")

    matched_records, unmatched_records = match_image_and_label_records(
        source_dirs=[("Train", train_src), ("Val", val_src)]
    )

    if not matched_records:
        raise RuntimeError("No matched image-label pairs found in source directories.")

    validated_pairs = []
    for record in matched_records:
        is_valid, boxes, _ = parse_and_validate_yolo_annotation(str(record["label_path"]))
        if is_valid:
            validated_pairs.append({**record, "boxes": boxes})

    splits = split_dataset_proportional(validated_pairs)
    staged_counts = stage_yolo_files(splits, yolo_dest)
    yaml_path = write_data_yaml(yolo_dest)
    audit = audit_staged_yolo_dataset(yolo_dest)

    return {
        "status": "success",
        "matched_count": len(matched_records),
        "validated_count": len(validated_pairs),
        "unmatched_count": len(unmatched_records),
        "staged_counts": staged_counts,
        "yaml_path": yaml_path,
        "audit": audit,
    }


if __name__ == "__main__":
    pipeline()
