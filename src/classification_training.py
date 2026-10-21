import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.tensorflow
from mlflow.models.signature import infer_signature
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import InceptionV3
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from sklearn.metrics import f1_score, recall_score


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
        raise RuntimeError("GPU acceleration is required for classification training, but no GPU was detected.")
    return []


def load_training_data(
    processed_dir: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, float], List[str]]:
    X_train = np.load(os.path.join(processed_dir, "X_train.npy"))
    y_train = np.load(os.path.join(processed_dir, "y_train.npy"))
    X_val = np.load(os.path.join(processed_dir, "X_val.npy"))
    y_val = np.load(os.path.join(processed_dir, "y_val.npy"))
    classes = list(np.load(os.path.join(processed_dir, "label_classes.npy"), allow_pickle=True))

    weights_file = os.path.join(processed_dir, "class_weights.npy")
    if os.path.exists(weights_file):
        raw_weights = np.load(weights_file)
        class_weights = {i: float(raw_weights[i]) for i in range(len(raw_weights))}
    else:
        class_weights = {i: 1.0 for i in range(len(classes))}

    return X_train, y_train, X_val, y_val, class_weights, classes


def build_model(num_classes: int, dropout_rate: float = 0.40) -> Tuple[Model, Model]:
    base_model = InceptionV3(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(dropout_rate)(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(dropout_rate / 2.0)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=outputs)
    return model, base_model


def plot_learning_curves(history: Dict[str, List[float]], output_path: str, title: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, len(history["loss"]) + 1)

    axes[0].plot(epochs_range, history["loss"], label="Train Loss", color="#2563eb", lw=2)
    axes[0].plot(epochs_range, history["val_loss"], label="Val Loss", color="#dc2626", lw=2)
    axes[0].set_title(f"{title} — Loss Curves", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(epochs_range, history["accuracy"], label="Train Accuracy", color="#2563eb", lw=2)
    axes[1].plot(epochs_range, history["val_accuracy"], label="Val Accuracy", color="#16a34a", lw=2)
    axes[1].set_title(f"{title} — Accuracy Curves", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def train_feature_extraction(
    model: Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weights: Dict[int, float],
    hparams: Dict[str, object],
    model_dir: str,
) -> Tuple[Dict[str, List[float]], str, str, float]:
    best_loss_path = os.path.join(model_dir, "brainscan_inceptionv3_best.keras")
    best_acc_path = os.path.join(model_dir, "brainscan_inceptionv3_best_accuracy.keras")

    callbacks = [
        ModelCheckpoint(
            filepath=best_loss_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=0,
        ),
        ModelCheckpoint(
            filepath=best_acc_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=0,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=0,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=0,
        ),
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(hparams["lr_feature_extraction"])),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=float(hparams["label_smoothing"])
        ),
        metrics=["accuracy"],
    )

    t0 = time.time()
    hist = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=int(hparams["epochs_feature_extraction"]),
        batch_size=int(hparams["batch_size"]),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.time() - t0
    return hist.history, best_loss_path, best_acc_path, elapsed


def train_fine_tuning(
    model: Model,
    base_model: Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weights: Dict[int, float],
    hparams: Dict[str, object],
    model_dir: str,
) -> Tuple[Dict[str, List[float]], str, str, float]:
    best_loss_path = os.path.join(model_dir, "brainscan_inceptionv3_best_finetuned.keras")
    best_acc_path = os.path.join(model_dir, "brainscan_inceptionv3_best_finetuned_accuracy.keras")

    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - int(hparams["fine_tune_last_n"])

    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    callbacks = [
        ModelCheckpoint(
            filepath=best_loss_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=0,
        ),
        ModelCheckpoint(
            filepath=best_acc_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=0,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=0,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=0,
        ),
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(hparams["lr_fine_tuning"])),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=float(hparams["label_smoothing"])
        ),
        metrics=["accuracy"],
    )

    t0 = time.time()
    hist = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=int(hparams["epochs_fine_tuning"]),
        batch_size=int(hparams["batch_size"]),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.time() - t0
    return hist.history, best_loss_path, best_acc_path, elapsed


def setup_mlflow(
    tracking_uri: Optional[str] = None,
    experiment_name: Optional[str] = None,
    fallback_db_path: Optional[str] = None,
) -> str:
    target_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    exp_name = experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME", "BrainScanV2")

    active_uri = target_uri
    try:
        with urllib.request.urlopen(target_uri, timeout=2):
            mlflow.set_tracking_uri(target_uri)
    except Exception:
        fallback = fallback_db_path or "sqlite:///mlflow.db"
        mlflow.set_tracking_uri(fallback)
        active_uri = fallback

    mlflow.set_experiment(exp_name)
    return active_uri


def log_candidate_models_to_mlflow(
    candidate_specs: List[Dict[str, object]],
    X_val_sample: np.ndarray,
    hparams: Dict[str, object],
    base_model_layer_count: int,
) -> List[Dict[str, str]]:
    registered_runs = []

    for item in candidate_specs:
        run_name = str(item["run_name"])
        registered_name = str(item["registered_model_name"])
        model_path = str(item["model_path"])

        if not os.path.exists(model_path):
            continue

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id

            mlflow.set_tag("model_family", "InceptionV3")
            mlflow.set_tag("mlflow.note.content", "BrainScan InceptionV3 candidate — " + str(item.get("phase", "")) + " checkpoint by " + str(item.get("checkpoint_metric", "")))
            mlflow.set_tag("brainscan_version", "v2")
            mlflow.set_tag("phase", str(item["phase"]))
            mlflow.set_tag("checkpoint_metric", str(item["checkpoint_metric"]))
            mlflow.set_tag("architecture", "InceptionV3-GoogLeNet")
            mlflow.set_tag("pretrained_weights", "ImageNet")
            mlflow.set_tag("num_classes", str(hparams["num_classes"]))
            mlflow.set_tag("input_shape", "(224, 224, 3)")

            mlflow.log_params({
                "img_size": str(hparams["img_size"]),
                "batch_size": int(hparams["batch_size"]),
                "phase": str(item["phase"]),
                "checkpoint_metric": str(item["checkpoint_metric"]),
                "learning_rate": float(item["learning_rate"]),
                "epochs": int(item["epochs"]),
                "dropout_rate": float(hparams["dropout_rate"]),
                "label_smoothing": float(hparams["label_smoothing"]),
                "trainable_backbone_layers": int(item["trainable_backbone_layers"]),
                "total_backbone_layers": base_model_layer_count,
                "loss_function": "CategoricalCrossentropy",
                "optimizer": "Adam",
            })

            hist = item["history"]
            for ep in range(len(hist["loss"])):
                mlflow.log_metric("loss", hist["loss"][ep], step=ep + 1)
                mlflow.log_metric("accuracy", hist["accuracy"][ep], step=ep + 1)
                mlflow.log_metric("val_loss", hist["val_loss"][ep], step=ep + 1)
                mlflow.log_metric("val_accuracy", hist["val_accuracy"][ep], step=ep + 1)

            mlflow.log_metric("eval_train_loss", float(item["train_loss"]))
            mlflow.log_metric("eval_train_accuracy", float(item["train_accuracy"]))
            mlflow.log_metric("eval_val_loss", float(item["val_loss"]))
            mlflow.log_metric("eval_val_accuracy", float(item["val_accuracy"]))
            mlflow.log_metric("val_loss", float(item["val_loss"]))
            mlflow.log_metric("val_accuracy", float(item["val_accuracy"]))
            if "val_macro_f1" in item:
                mlflow.log_metric("val_macro_f1", float(item["val_macro_f1"]))
            if "val_tumor_recall" in item:
                mlflow.log_metric("val_tumor_recall", float(item["val_tumor_recall"]))
            mlflow.log_metric("training_time_min", float(item["training_time_min"]))
            if "val_macro_precision" in item:
                mlflow.log_metric("val_macro_precision", float(item["val_macro_precision"]))
            if "val_macro_recall" in item:
                mlflow.log_metric("val_macro_recall", float(item["val_macro_recall"]))
            if "val_weighted_f1" in item:
                mlflow.log_metric("val_weighted_f1", float(item["val_weighted_f1"]))
            mlflow.log_metric("eval_train_macro_f1", float(item.get("val_macro_f1", 0.0)))
            mlflow.log_metric("eval_train_tumor_recall", float(item.get("val_tumor_recall", 0.0)))

            plot_file = str(item.get("plot_path", ""))
            if plot_file and os.path.exists(plot_file):
                mlflow.log_artifact(plot_file)

            hist_file = str(item.get("history_json_path", ""))
            if hist_file and os.path.exists(hist_file):
                mlflow.log_artifact(hist_file)

            mlflow.log_artifact(model_path)

            loaded_candidate = tf.keras.models.load_model(model_path)
            sample_preds = loaded_candidate.predict(X_val_sample, verbose=0)
            sig = infer_signature(X_val_sample, sample_preds)

            mlflow.tensorflow.log_model(
                model=loaded_candidate,
                name="model",
                signature=sig,
                input_example=X_val_sample,
                registered_model_name=registered_name,
            )

            registered_ver = None
            registration_status = "unresolved"
            try:
                client = MlflowClient()
                v_list = client.search_model_versions(f"name = '{registered_name}'")
                if v_list:
                    match_v = next((v for v in v_list if getattr(v, "run_id", None) == run_id), None)
                    if match_v is not None and getattr(match_v, "version", None):
                        registered_ver = str(match_v.version)
                        registration_status = "resolved"
            except Exception:
                registered_ver = None
                registration_status = "unresolved"

            registered_runs.append({
                "candidate_key": item.get("candidate_key", run_name),
                "run_name": run_name,
                "run_id": run_id,
                "registered_model_name": registered_name,
                "registered_version": registered_ver,
                "checkpoint_path": model_path,
                "registration_status": registration_status,
            })

    return registered_runs


def pipeline(
    processed_dir: Optional[str] = None,
    model_dir: Optional[str] = None,
    reports_dir: Optional[str] = None,
    tracking_uri: Optional[str] = None,
    experiment_name: Optional[str] = None,
    require_gpu: bool = False,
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

    os.makedirs(mdl_dir, exist_ok=True)
    os.makedirs(rep_dir, exist_ok=True)

    gpu_devices = configure_gpu(require_gpu=require_gpu)

    X_train, y_train, X_val, y_val, class_weights, classes = load_training_data(proc_dir)

    hparams = {
        "img_size": (224, 224),
        "batch_size": 32,
        "lr_feature_extraction": 4e-4,
        "lr_fine_tuning": 3e-5,
        "epochs_feature_extraction": 60,
        "epochs_fine_tuning": 50,
        "fine_tune_last_n": 100,
        "dropout_rate": 0.40,
        "label_smoothing": 0.01,
        "num_classes": len(classes),
    }

    model, base_model = build_model(len(classes), float(hparams["dropout_rate"]))

    hist_fe, fe_best_loss, fe_best_acc, fe_time = train_feature_extraction(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        class_weights=class_weights,
        hparams=hparams,
        model_dir=mdl_dir,
    )

    plot_fe_path = os.path.join(rep_dir, "learning_curves_feature_extraction.png")
    plot_learning_curves(hist_fe, plot_fe_path, "InceptionV3 Feature Extraction")

    hist_ft, ft_best_loss, ft_best_acc, ft_time = train_fine_tuning(
        model=model,
        base_model=base_model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        class_weights=class_weights,
        hparams=hparams,
        model_dir=mdl_dir,
    )

    plot_ft_path = os.path.join(rep_dir, "learning_curves_fine_tuning.png")
    plot_learning_curves(hist_ft, plot_ft_path, "InceptionV3 Fine-Tuning")

    hist_path_fe = os.path.join(mdl_dir, "training_history_feature_extraction.json")
    hist_path_ft = os.path.join(mdl_dir, "training_history_fine_tuning.json")
    with open(hist_path_fe, "w") as f:
        json.dump(hist_fe, f, indent=2)
    with open(hist_path_ft, "w") as f:
        json.dump(hist_ft, f, indent=2)

    active_tracking_uri = setup_mlflow(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        fallback_db_path=f"sqlite:///{os.path.join(mdl_dir, '..', 'mlflow.db')}",
    )

    def eval_candidate(path: str) -> Tuple[float, float, float, float, float, float]:
        cand = tf.keras.models.load_model(path)
        tr = cand.evaluate(X_train, y_train, verbose=0, return_dict=True)
        va = cand.evaluate(X_val, y_val, verbose=0, return_dict=True)
        va_preds = cand.predict(X_val, verbose=0)
        y_val_int = np.argmax(y_val, axis=1)
        va_preds_int = np.argmax(va_preds, axis=1)
        v_macro_f1 = float(f1_score(y_val_int, va_preds_int, average="macro", zero_division=0))
        tumor_indices = [i for i, c in enumerate(classes) if c != "No Tumor"] if classes else [0, 1, 3]
        y_true_binary = [1 if y in tumor_indices else 0 for y in y_val_int]
        y_pred_binary = [1 if p in tumor_indices else 0 for p in va_preds_int]
        v_tumor_rec = float(recall_score(y_true_binary, y_pred_binary, zero_division=0))
        return float(tr["loss"]), float(tr["accuracy"]), float(va["loss"]), float(va["accuracy"]), v_macro_f1, v_tumor_rec

    fe_loss_tr_l, fe_loss_tr_a, fe_loss_va_l, fe_loss_va_a, fe_loss_va_f1, fe_loss_va_rec = eval_candidate(fe_best_loss)
    fe_acc_tr_l, fe_acc_tr_a, fe_acc_va_l, fe_acc_va_a, fe_acc_va_f1, fe_acc_va_rec = eval_candidate(fe_best_acc)
    ft_loss_tr_l, ft_loss_tr_a, ft_loss_va_l, ft_loss_va_a, ft_loss_va_f1, ft_loss_va_rec = eval_candidate(ft_best_loss)
    ft_acc_tr_l, ft_acc_tr_a, ft_acc_va_l, ft_acc_va_a, ft_acc_va_f1, ft_acc_va_rec = eval_candidate(ft_best_acc)

    candidate_specs = [
        {
            "candidate_key": "FE_BestLoss",
            "history_json_path": hist_path_fe,
            "run_name": "InceptionV3_FeatureExtraction_BestLoss",
            "registered_model_name": "BrainScan_InceptionV3_FeatureExtraction_BestLoss",
            "model_path": fe_best_loss,
            "phase": "feature_extraction",
            "checkpoint_metric": "val_loss",
            "learning_rate": hparams["lr_feature_extraction"],
            "epochs": hparams["epochs_feature_extraction"],
            "trainable_backbone_layers": 0,
            "train_loss": fe_loss_tr_l,
            "train_accuracy": fe_loss_tr_a,
            "val_loss": fe_loss_va_l,
            "val_accuracy": fe_loss_va_a,
            "val_macro_f1": fe_loss_va_f1,
            "val_tumor_recall": fe_loss_va_rec,
            "history": hist_fe,
            "plot_path": plot_fe_path,
            "training_time_min": fe_time / 60.0,
        },
        {
            "candidate_key": "FE_BestAcc",
            "history_json_path": hist_path_fe,
            "run_name": "InceptionV3_FeatureExtraction_BestAccuracy",
            "registered_model_name": "BrainScan_InceptionV3_FeatureExtraction_BestAccuracy",
            "model_path": fe_best_acc,
            "phase": "feature_extraction",
            "checkpoint_metric": "val_accuracy",
            "learning_rate": hparams["lr_feature_extraction"],
            "epochs": hparams["epochs_feature_extraction"],
            "trainable_backbone_layers": 0,
            "train_loss": fe_acc_tr_l,
            "train_accuracy": fe_acc_tr_a,
            "val_loss": fe_acc_va_l,
            "val_accuracy": fe_acc_va_a,
            "val_macro_f1": fe_acc_va_f1,
            "val_tumor_recall": fe_acc_va_rec,
            "history": hist_fe,
            "plot_path": plot_fe_path,
            "training_time_min": fe_time / 60.0,
        },
        {
            "candidate_key": "FT_BestLoss",
            "history_json_path": hist_path_ft,
            "run_name": "InceptionV3_FineTuning_BestLoss",
            "registered_model_name": "BrainScan_InceptionV3_FineTuning_BestLoss",
            "model_path": ft_best_loss,
            "phase": "fine_tuning",
            "checkpoint_metric": "val_loss",
            "learning_rate": hparams["lr_fine_tuning"],
            "epochs": hparams["epochs_fine_tuning"],
            "trainable_backbone_layers": int(hparams["fine_tune_last_n"]),
            "train_loss": ft_loss_tr_l,
            "train_accuracy": ft_loss_tr_a,
            "val_loss": ft_loss_va_l,
            "val_accuracy": ft_loss_va_a,
            "val_macro_f1": ft_loss_va_f1,
            "val_tumor_recall": ft_loss_va_rec,
            "history": hist_ft,
            "plot_path": plot_ft_path,
            "training_time_min": ft_time / 60.0,
        },
        {
            "candidate_key": "FT_BestAcc",
            "history_json_path": hist_path_ft,
            "run_name": "InceptionV3_FineTuning_BestAccuracy",
            "registered_model_name": "BrainScan_InceptionV3_FineTuning_BestAccuracy",
            "model_path": ft_best_acc,
            "phase": "fine_tuning",
            "checkpoint_metric": "val_accuracy",
            "learning_rate": hparams["lr_fine_tuning"],
            "epochs": hparams["epochs_fine_tuning"],
            "trainable_backbone_layers": int(hparams["fine_tune_last_n"]),
            "train_loss": ft_acc_tr_l,
            "train_accuracy": ft_acc_tr_a,
            "val_loss": ft_acc_va_l,
            "val_accuracy": ft_acc_va_a,
            "val_macro_f1": ft_acc_va_f1,
            "val_tumor_recall": ft_acc_va_rec,
            "history": hist_ft,
            "plot_path": plot_ft_path,
            "training_time_min": ft_time / 60.0,
        },
    ]

    registered_runs = log_candidate_models_to_mlflow(
        candidate_specs=candidate_specs,
        X_val_sample=X_val[:2],
        hparams=hparams,
        base_model_layer_count=len(base_model.layers),
    )

    candidates_meta = {}
    for r in registered_runs:
        k = r.get("candidate_key")
        if k:
            candidates_meta[k] = r
    candidates_meta_file = os.path.join(mdl_dir, "classification_candidates_metadata.json")
    with open(candidates_meta_file, "w") as f:
        json.dump(candidates_meta, f, indent=2)

    return {
        "status": "success",
        "gpus": gpu_devices,
        "classes": classes,
        "tracking_uri": active_tracking_uri,
        "registered_runs": registered_runs,
        "history_files": {
            "feature_extraction": hist_path_fe,
            "fine_tuning": hist_path_ft,
        },
        "plot_files": {
            "feature_extraction": plot_fe_path,
            "fine_tuning": plot_ft_path,
        },
    }


if __name__ == "__main__":
    pipeline()
