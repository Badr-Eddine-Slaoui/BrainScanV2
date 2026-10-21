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


def stage_production_champion(
    champion_key: str,
    champion_val_metrics: Dict[str, float],
    champion_test_metrics: Dict[str, float],
    catalog: Dict[str, Dict[str, str]],
    model_dir: str,
    processed_dir: str,
    classes: List[str],
    mlflow_registered_model: str,
    mlflow_run_id: Optional[str],
    mlflow_registered_version: Optional[str],
    production_alias: str,
) -> Dict[str, object]:
    info = catalog[champion_key]
    champion_path = info["path"]
    champion_name = info["display_name"]

    prod_dir = os.path.join(model_dir, "production")
    os.makedirs(prod_dir, exist_ok=True)

    prod_model_dest = os.path.join(prod_dir, "brainscan_inceptionv3_champion.keras")

    if os.path.exists(champion_path):
        shutil.copy2(champion_path, prod_model_dest)

    labels_src = os.path.join(processed_dir, "label_classes.npy")
    if os.path.exists(labels_src):
        shutil.copy2(labels_src, os.path.join(prod_dir, "label_classes.npy"))

    metadata = {
        "model_key": champion_key,
        "model_name": champion_name,
        "source_checkpoint": champion_path,
        "architecture": "InceptionV3 (GoogLeNet V3)",
        "input_resolution": [224, 224, 3],
        "pixel_scaling": "[-1.0, 1.0] via InceptionV3 preprocess_input",
        "class_mapping": {idx: cls_name for idx, cls_name in enumerate(classes)},
        "classes": classes,
        "mlflow_registered_model": mlflow_registered_model,
        "mlflow_run_id": mlflow_run_id,
        "mlflow_registered_version": mlflow_registered_version,
        "production_alias": production_alias,
        "selection_basis": "Validation set — Highest Macro F1, Highest Tumor Recall, Lowest Validation Loss",
        "selection_metrics": {
            "val_loss": champion_val_metrics["Loss"],
            "val_accuracy": champion_val_metrics["Accuracy"],
            "val_macro_f1": champion_val_metrics["Macro F1"],
            "val_tumor_recall": champion_val_metrics["Tumor Recall"],
        },
        "final_test_metrics": {
            "test_loss": champion_test_metrics["Loss"],
            "test_accuracy": champion_test_metrics["Accuracy"],
            "test_macro_precision": champion_test_metrics["Macro Precision"],
            "test_macro_recall": champion_test_metrics["Macro Recall"],
            "test_macro_f1": champion_test_metrics["Macro F1"],
            "test_tumor_recall": champion_test_metrics["Tumor Recall"],
        },
    }

    meta_file = os.path.join(prod_dir, "production_metadata.json")
    with open(meta_file, "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "champion_key": champion_key,
        "champion_name": champion_name,
        "champion_mlflow_name": mlflow_registered_model,
        "production_model_path": prod_model_dest,
        "metadata_path": meta_file,
        "metadata": metadata,
    }


def update_mlflow_production_alias(
    registered_model_name: str,
    alias: str = "production",
    tracking_uri: Optional[str] = None,
    source_run_id: Optional[str] = None,
    expected_version: Optional[str] = None,
) -> Tuple[bool, Optional[str], Optional[str], str, bool]:
    if not source_run_id:
        return False, None, None, "unresolved candidate registration: source run ID is missing", True
    if not expected_version:
        return False, None, None, "unresolved candidate registration: expected registered version is missing", True

    target_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    try:
        with urllib.request.urlopen(target_uri, timeout=2):
            pass
    except Exception as exc:
        return False, None, None, f"MLflow tracking server unreachable at {target_uri}: {exc}", True

    try:
        client = MlflowClient(tracking_uri=target_uri)

        prior_prod_version = None
        try:
            prior_prod_obj = client.get_model_version_by_alias(registered_model_name, alias)
            if prior_prod_obj and getattr(prior_prod_obj, "version", None):
                prior_prod_version = str(prior_prod_obj.version)
        except Exception:
            prior_prod_version = None

        prior_champ_version = None
        try:
            prior_champ_obj = client.get_model_version_by_alias(registered_model_name, "Champion")
            if prior_champ_obj and getattr(prior_champ_obj, "version", None):
                prior_champ_version = str(prior_champ_obj.version)
        except Exception:
            prior_champ_version = None

        versions = client.search_model_versions(f"name = '{registered_model_name}'")
        if not versions:
            return False, None, None, f"no registered model versions found for '{registered_model_name}'", True

        matching_versions = [v for v in versions if getattr(v, "run_id", None) == source_run_id]
        if not matching_versions:
            return False, None, None, f"model identity mismatch: no version of '{registered_model_name}' matches source run ID '{source_run_id}'", True

        target_version_obj = matching_versions[0]
        actual_version = str(target_version_obj.version)
        if str(expected_version) != actual_version:
            return False, None, None, f"model identity mismatch: version '{actual_version}' for run '{source_run_id}' does not match expected version '{expected_version}'", True

        if getattr(target_version_obj, "run_id", None) != source_run_id:
            return False, None, None, "pre-promotion verification failed: run ID mismatch", True

        def _rollback_aliases() -> bool:
            p_restored = False
            c_restored = False
            try:
                if prior_prod_version:
                    client.set_registered_model_alias(registered_model_name, alias, prior_prod_version)
                    chk = client.get_model_version_by_alias(registered_model_name, alias)
                    p_restored = bool(chk and str(chk.version) == str(prior_prod_version))
                else:
                    client.delete_registered_model_alias(registered_model_name, alias)
                    p_restored = True
            except Exception:
                p_restored = False

            try:
                if prior_champ_version:
                    client.set_registered_model_alias(registered_model_name, "Champion", prior_champ_version)
                    chk = client.get_model_version_by_alias(registered_model_name, "Champion")
                    c_restored = bool(chk and str(chk.version) == str(prior_champ_version))
                else:
                    client.delete_registered_model_alias(registered_model_name, "Champion")
                    c_restored = True
            except Exception:
                c_restored = False

            return p_restored and c_restored

        alias_assigned = False
        try:
            client.set_registered_model_alias(registered_model_name, alias, actual_version)
            alias_assigned = True
            client.set_registered_model_alias(registered_model_name, "Champion", actual_version)
        except Exception as assign_err:
            if alias_assigned:
                restored = _rollback_aliases()
                if restored:
                    return False, None, None, f"alias assignment failed: {assign_err}; previous aliases successfully restored", True
                return False, None, None, f"alias assignment failed: {assign_err}; warning: partial promotion failure occurred and previous aliases could not be guaranteed", False
            return False, None, None, f"alias assignment failed: {assign_err}", True

        readback_alias_v = client.get_model_version_by_alias(registered_model_name, alias)
        readback_champ_v = client.get_model_version_by_alias(registered_model_name, "Champion")

        verification_failure = None
        if not readback_alias_v or str(readback_alias_v.version) != actual_version:
            verification_failure = f"post-assignment verification failed: alias '{alias}' does not point to version '{actual_version}'"
        elif getattr(readback_alias_v, "run_id", None) != source_run_id:
            verification_failure = f"post-assignment verification failed: version under alias '{alias}' has run ID mismatch"
        elif not readback_champ_v or str(readback_champ_v.version) != actual_version:
            verification_failure = f"post-assignment verification failed: alias 'Champion' does not point to version '{actual_version}'"
        elif getattr(readback_champ_v, "run_id", None) != source_run_id:
            verification_failure = f"post-assignment verification failed: version under alias 'Champion' has run ID mismatch"

        if verification_failure:
            restored = _rollback_aliases()
            if restored:
                return False, None, None, f"{verification_failure}; previous aliases successfully restored ({prior_prod_version})", True
            return False, None, None, f"{verification_failure}; warning: partial promotion failure occurred and previous aliases could not be guaranteed", False

        return True, actual_version, source_run_id, "success", True
    except Exception as exc:
        return False, None, None, f"MLflow alias assignment or verification exception: {exc}", False


def pipeline(
    processed_dir: Optional[str] = None,
    model_dir: Optional[str] = None,
    reports_dir: Optional[str] = None,
    tracking_uri: Optional[str] = None,
) -> Dict[str, object]:
    base_dir = Path(__file__).resolve().parent.parent
    if processed_dir is None or model_dir is None or reports_dir is None:
        from src.notebook_run_utils import get_or_create_notebook_run_tag, get_notebook_artifact_paths
        run_tag = get_or_create_notebook_run_tag(base_dir / "reports", base_dir / "model", base_dir / "data")
        paths = get_notebook_artifact_paths(run_tag, base_dir / "reports", base_dir / "model", base_dir / "data")
        proc_dir = processed_dir or str(paths["data_processed"])
        mdl_dir = model_dir or str(paths["model_classifier"])
        rep_dir = reports_dir or str(paths["reports_classifier"])
    else:
        proc_dir = processed_dir
        mdl_dir = model_dir
        rep_dir = reports_dir

    configure_gpu()

    X_val, y_val, X_test, y_test, classes = load_split_data(proc_dir)
    y_val_int = np.argmax(y_val, axis=1)

    catalog = get_model_catalog(mdl_dir)

    val_predictions, val_metrics = evaluate_all_candidates_on_validation(catalog, X_val, y_val, classes)

    if not val_metrics:
        raise RuntimeError("No candidate models could be evaluated from " + mdl_dir)

    val_cm_path = os.path.join(rep_dir, "validation_comparative_confusion_matrices.png")
    plot_all_validation_confusion_matrices(val_predictions, y_val_int, classes, catalog, val_cm_path)

    val_csv_path = os.path.join(rep_dir, "validation_model_comparison_metrics.csv")
    build_validation_comparison_dataframe(val_metrics, catalog, val_csv_path)

    champion_key = select_champion_from_validation(val_metrics, catalog)
    champion_val_metrics = val_metrics[champion_key]
    champion_info = catalog[champion_key]

    y_true_int, y_pred_int, test_metrics = evaluate_single_candidate_on_test(
        champion_key, catalog, X_test, y_test, classes
    )

    test_cm_path = os.path.join(rep_dir, "champion_test_confusion_matrix.png")
    plot_champion_confusion_matrix(y_true_int, y_pred_int, classes, champion_info["display_name"], test_cm_path)

    candidates_meta_file = os.path.join(mdl_dir, "classification_candidates_metadata.json")
    candidate_run_id = None
    candidate_version = None
    candidate_model_name = None
    candidate_reg_status = None
    if os.path.exists(candidates_meta_file):
        try:
            with open(candidates_meta_file, "r") as cm_f:
                c_meta = json.load(cm_f)
            if champion_key in c_meta:
                candidate_run_id = c_meta[champion_key].get("run_id")
                candidate_version = c_meta[champion_key].get("registered_version")
                candidate_model_name = c_meta[champion_key].get("registered_model_name")
                candidate_reg_status = c_meta[champion_key].get("registration_status")
        except Exception:
            pass

    expected_model_name = champion_info.get("mlflow_name")
    if (
        candidate_reg_status == "unresolved"
        or not candidate_run_id
        or not candidate_version
        or not candidate_model_name
        or str(candidate_model_name) != str(expected_model_name)
    ):
        promotion_success = False
        assigned_version = None
        resolved_run_id = None
        restoration_guaranteed = True
        promotion_error = f"Candidate '{champion_key}' identity check failed (status={candidate_reg_status}, model={candidate_model_name}, expected={expected_model_name}, version={candidate_version}, run_id={candidate_run_id}); refusing production promotion"
    else:
        try:
            from mlflow.tracking import MlflowClient as _PrePromotionClient
            _pre_client = _PrePromotionClient(tracking_uri=tracking_uri)
            _pre_val_map = {
                "val_loss": float(champion_val_metrics["Loss"]),
                "val_accuracy": float(champion_val_metrics["Accuracy"]),
                "val_macro_f1": float(champion_val_metrics["Macro F1"]),
                "val_tumor_recall": float(champion_val_metrics["Tumor Recall"]),
                "val_macro_precision": float(champion_val_metrics.get("Macro Precision", 0.0)),
                "val_macro_recall": float(champion_val_metrics.get("Macro Recall", 0.0)),
                "val_weighted_f1": float(champion_val_metrics.get("Weighted F1", 0.0)),
            }
            for _mk, _mv in _pre_val_map.items():
                _pre_client.log_metric(candidate_run_id, _mk, _mv)
            _pre_test_map = {
                "test_loss": float(test_metrics["Loss"]),
                "test_accuracy": float(test_metrics["Accuracy"]),
                "test_macro_precision": float(test_metrics["Macro Precision"]),
                "test_macro_recall": float(test_metrics["Macro Recall"]),
                "test_macro_f1": float(test_metrics["Macro F1"]),
                "test_tumor_recall": float(test_metrics["Tumor Recall"]),
                "test_weighted_f1": float(test_metrics.get("Weighted F1", 0.0)),
            }
            for _mk, _mv in _pre_test_map.items():
                _pre_client.log_metric(candidate_run_id, _mk, _mv)
        except Exception:
            pass
        promotion_success, assigned_version, resolved_run_id, promotion_error, restoration_guaranteed = update_mlflow_production_alias(
            registered_model_name=expected_model_name,
            alias="production",
            tracking_uri=tracking_uri,
            source_run_id=candidate_run_id,
            expected_version=candidate_version,
        )

    if promotion_success and assigned_version and resolved_run_id:
        staging_info = stage_production_champion(
            champion_key=champion_key,
            champion_val_metrics=champion_val_metrics,
            champion_test_metrics=test_metrics,
            catalog=catalog,
            model_dir=mdl_dir,
            processed_dir=proc_dir,
            classes=classes,
            mlflow_registered_model=champion_info["mlflow_name"],
            mlflow_run_id=resolved_run_id,
            mlflow_registered_version=assigned_version,
            production_alias="production",
        )
        metadata_path = staging_info["metadata_path"]
        pipeline_status = "success"
        promotion_status = "promoted"
        try:
            import mlflow as _mlflow_log
            _mlflow_log.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
            with _mlflow_log.start_run(run_id=resolved_run_id):
                if os.path.exists(metadata_path):
                    _mlflow_log.log_artifact(metadata_path, artifact_path="production")
                if os.path.exists(val_cm_path):
                    _mlflow_log.log_artifact(val_cm_path, artifact_path="reports")
                if os.path.exists(test_cm_path):
                    _mlflow_log.log_artifact(test_cm_path, artifact_path="reports")
                if os.path.exists(val_csv_path):
                    _mlflow_log.log_artifact(val_csv_path, artifact_path="reports")
                _labels_src = os.path.join(proc_dir, "label_classes.npy")
                if os.path.exists(_labels_src):
                    _mlflow_log.log_artifact(_labels_src, artifact_path="production")
                _mdl_dir = staging_info["production_model_path"]
                if os.path.exists(_mdl_dir):
                    _mlflow_log.log_artifact(_mdl_dir, artifact_path="production")
                _mlflow_log.set_tag("production_promoted", "true")
                _mlflow_log.set_tag("champion_key", champion_key)
                _mlflow_log.set_tag("production_alias", "production")
        except Exception:
            pass
        try:
            client = MlflowClient(tracking_uri=tracking_uri)
            val_metric_map = {
                "val_loss": float(champion_val_metrics["Loss"]),
                "val_accuracy": float(champion_val_metrics["Accuracy"]),
                "val_macro_f1": float(champion_val_metrics["Macro F1"]),
                "val_tumor_recall": float(champion_val_metrics["Tumor Recall"]),
                "val_macro_precision": float(champion_val_metrics.get("Macro Precision", 0.0)),
                "val_macro_recall": float(champion_val_metrics.get("Macro Recall", 0.0)),
                "val_weighted_f1": float(champion_val_metrics.get("Weighted F1", 0.0)),
            }
            for mk, mv in val_metric_map.items():
                client.log_metric(resolved_run_id, mk, mv)
            test_metric_map = {
                "test_loss": float(test_metrics["Loss"]),
                "test_accuracy": float(test_metrics["Accuracy"]),
                "test_macro_precision": float(test_metrics["Macro Precision"]),
                "test_macro_recall": float(test_metrics["Macro Recall"]),
                "test_macro_f1": float(test_metrics["Macro F1"]),
                "test_tumor_recall": float(test_metrics["Tumor Recall"]),
                "test_weighted_f1": float(test_metrics.get("Weighted F1", 0.0)),
            }
            for mk, mv in test_metric_map.items():
                client.log_metric(resolved_run_id, mk, mv)
            if os.path.exists(candidates_meta_file):
                with open(candidates_meta_file, "r") as cm_f:
                    c_meta_all = json.load(cm_f)
                for cand_k, cand_m in val_metrics.items():
                    c_run = c_meta_all.get(cand_k, {}).get("run_id") if isinstance(c_meta_all, dict) else None
                    if c_run:
                        client.log_metric(c_run, "val_loss", float(cand_m["Loss"]))
                        client.log_metric(c_run, "val_accuracy", float(cand_m["Accuracy"]))
                        client.log_metric(c_run, "val_macro_f1", float(cand_m["Macro F1"]))
                        client.log_metric(c_run, "val_tumor_recall", float(cand_m["Tumor Recall"]))
        except Exception:
            pass
    else:
        metadata_path = None
        pipeline_status = "promotion_failed"
        if restoration_guaranteed:
            promotion_status = "unpromoted_previous_preserved"
        else:
            promotion_status = "partial_promotion_failure"

    return {
        "status": pipeline_status,
        "promotion_status": promotion_status,
        "promotion_error": promotion_error if not promotion_success else None,
        "evaluated_models": list(val_metrics.keys()),
        "champion": champion_info["display_name"],
        "champion_key": champion_key,
        "champion_mlflow_name": champion_info["mlflow_name"],
        "assigned_version": assigned_version,
        "verified_run_id": resolved_run_id,
        "val_metrics_csv": val_csv_path,
        "val_confusion_matrix_plot": val_cm_path,
        "test_confusion_matrix_plot": test_cm_path,
        "metadata_path": metadata_path,
        "selection_val_metrics": champion_val_metrics,
        "final_test_metrics": test_metrics,
    }


if __name__ == "__main__":
    pipeline()
