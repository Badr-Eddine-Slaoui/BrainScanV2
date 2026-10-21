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
