from datetime import datetime, timedelta
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Dict, List, Optional, Tuple

from airflow.decorators import dag, task

logger = logging.getLogger("airflow.task")

PROJECT_DIR = Path("/opt/project")
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "model"
REPORTS_DIR = PROJECT_DIR / "reports"
AIRFLOW_PYTHON = os.getenv("AIRFLOW_PYTHON", "/home/airflow/ml-venv/bin/python")


def resolve_current_run_id() -> str:
    for get_ctx_fn in [
        lambda: __import__("airflow.sdk.definitions.context", fromlist=["get_current_context"]).get_current_context(),
        lambda: __import__("airflow.operators.python", fromlist=["get_current_context"]).get_current_context(),
    ]:
        try:
            ctx = get_ctx_fn()
            if "dag_run" in ctx and hasattr(ctx["dag_run"], "run_id"):
                return str(ctx["dag_run"].run_id)
            if "run_id" in ctx:
                return str(ctx["run_id"])
        except Exception:
            continue
    return f"manual_run_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"


def get_or_create_dag_run_tag(reports_base: Path, models_base: Path, data_base: Optional[Path] = None, run_id: Optional[str] = None) -> str:
    reports_dags = reports_base / "dags"
    models_dags = models_base / "dags"
    data_dags = (data_base or (reports_base.parent / "data")) / "dags"
    reports_dags.mkdir(parents=True, exist_ok=True)
    models_dags.mkdir(parents=True, exist_ok=True)
    data_dags.mkdir(parents=True, exist_ok=True)

    active_run_id = run_id or resolve_current_run_id()
    mapping_file = reports_dags / ".run_mapping.json"
    lock_file = reports_dags / ".run_mapping.lock"

    with open(lock_file, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            mapping = {}
            if mapping_file.exists():
                try:
                    with open(mapping_file, "r", encoding="utf-8") as mf:
                        mapping = json.load(mf)
                except Exception:
                    mapping = {}

            if active_run_id in mapping:
                tag = str(mapping[active_run_id])
            else:
                existing_numbers = []
                for base in [reports_dags, models_dags, data_dags]:
                    if base.exists():
                        for item in base.iterdir():
                            if item.is_dir():
                                match = re.match(r"^dag-(\d+)$", item.name)
                                if match:
                                    existing_numbers.append(int(match.group(1)))
                for allocated_tag in mapping.values():
                    match = re.match(r"^dag-(\d+)$", str(allocated_tag))
                    if match:
                        existing_numbers.append(int(match.group(1)))

                next_num = max(existing_numbers, default=0) + 1
                tag = f"dag-{next_num}"
                mapping[active_run_id] = tag

                temp_file = reports_dags / f".run_mapping.tmp.{os.getpid()}"
                with open(temp_file, "w", encoding="utf-8") as mf:
                    json.dump(mapping, mf, indent=2)
                temp_file.replace(mapping_file)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)

    return tag


def get_run_artifact_paths(run_tag: str) -> Dict[str, Path]:
    paths = {
        "reports_classifier": REPORTS_DIR / "dags" / run_tag / "classifier",
        "reports_yolo": REPORTS_DIR / "dags" / run_tag / "yolo",
        "model_classifier": MODEL_DIR / "dags" / run_tag / "classifier",
        "model_classifier_production": MODEL_DIR / "dags" / run_tag / "classifier" / "production",
        "model_yolo": MODEL_DIR / "dags" / run_tag / "yolo",
        "data_classifier": DATA_DIR / "dags" / run_tag / "classifier",
        "data_yolo": DATA_DIR / "dags" / run_tag / "yolo",
        "data_processed": DATA_DIR / "dags" / run_tag / "processed",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


@dag(
    dag_id="brainscan_training_pipeline",
    description="BrainScan V2 Training Pipeline: InceptionV3 and YOLOv8 MLflow Production Workflows",
    schedule="@daily",
    start_date=datetime(2026, 10, 27),
    catchup=True,
    max_active_runs=1,
    tags=["brainscan", "v2", "classification", "yolo", "mlflow", "production"],
    default_args={
        "owner": "Badr Eddine Slaoui",
        "depends_on_past": False,
        "email_on_failure": False,
        "email_on_retry": False,
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    },
)
def brainscan_training_pipeline():

    @task(task_id="initialize_pipeline_directories")
    def init_run_directories_task() -> Dict[str, str]:
        run_tag = get_or_create_dag_run_tag(REPORTS_DIR, MODEL_DIR, DATA_DIR)
        paths = get_run_artifact_paths(run_tag)
        logger.info(f"Initialized isolated artifact directory structure for '{run_tag}':")
        logger.info(f"  Data Classifier: {paths['data_classifier']}")
        logger.info(f"  Data YOLO: {paths['data_yolo']}")
        logger.info(f"  Data Processed: {paths['data_processed']}")
        logger.info(f"  Reports Classifier: {paths['reports_classifier']}")
        logger.info(f"  Reports YOLO: {paths['reports_yolo']}")
        logger.info(f"  Model Classifier: {paths['model_classifier']}")
        logger.info(f"  Model YOLO: {paths['model_yolo']}")
        return {
            "run_tag": run_tag,
            "data_classifier": str(paths["data_classifier"]),
            "data_yolo": str(paths["data_yolo"]),
            "data_processed": str(paths["data_processed"]),
            "reports_classifier": str(paths["reports_classifier"]),
            "reports_yolo": str(paths["reports_yolo"]),
            "model_classifier": str(paths["model_classifier"]),
            "model_yolo": str(paths["model_yolo"]),
        }

    @task.external_python(python=AIRFLOW_PYTHON, task_id="classification_data_preprocessing")
    def classification_data_preprocessing_task(run_tag: str) -> Dict[str, object]:
        import logging
        import os
        from pathlib import Path
        import shutil
        import sys

        sys.path.insert(0, "/opt/project")
        logger = logging.getLogger("airflow.task")
        logger.info(f"Initiating classification dataset verification and preprocessing for run '{run_tag}'...")

        project_dir = Path("/opt/project")
        data_base = project_dir / "data"
        raw_train_dir = data_base / "Train"
        raw_val_dir = data_base / "Val"
        run_data_classifier = data_base / "dags" / run_tag / "classifier"
        staging_dir = run_data_classifier / "staged_splits"
        processed_dir = data_base / "dags" / run_tag / "processed"
        reports_dir = project_dir / "reports" / "dags" / run_tag / "classifier"
        run_data_classifier.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        from src.data_loading_preprocessing import pipeline as run_preprocessing

        summary = run_preprocessing(
            train_source_dir=str(raw_train_dir),
            val_source_dir=str(raw_val_dir),
            staging_dir=str(staging_dir),
            processed_dir=str(processed_dir),
            reports_dir=str(reports_dir),
        )

        logger.info(f"Preprocessing completed. Processed samples: {summary.get('tensors')}")
        return {
            "status": summary.get("status"),
            "class_names": summary.get("class_names"),
            "verified_count": summary.get("verified_count"),
            "duplicates_removed": summary.get("duplicates_removed"),
            "data_classifier_dir": str(run_data_classifier),
            "data_processed_dir": str(processed_dir),
            "reports_dir": str(reports_dir),
        }

    @task.external_python(python=AIRFLOW_PYTHON, task_id="classification_eda")
    def classification_eda_task(run_tag: str) -> Dict[str, object]:
        import logging
        import os
        from pathlib import Path
        import sys

        sys.path.insert(0, "/opt/project")
        logger = logging.getLogger("airflow.task")
        logger.info(f"Executing classification exploratory data analysis for run '{run_tag}'...")

        project_dir = Path("/opt/project")
        data_base = project_dir / "data"
        processed_dir = data_base / "dags" / run_tag / "processed"
        if not processed_dir.exists():
            raise FileNotFoundError(f"Run-isolated processed data not found: {processed_dir}")
        reports_dir = project_dir / "reports" / "dags" / run_tag / "classifier"
        reports_dir.mkdir(parents=True, exist_ok=True)

        from src.eda_visualization import pipeline as run_eda

        summary = run_eda(
            processed_dir=str(processed_dir),
            dataset_dir=str(data_base / "Train"),
            reports_dir=str(reports_dir),
        )
        logger.info(f"EDA completed. Reports generated: {summary.get('report_plots')}")
        return {
            "status": summary.get("status"),
            "sample_counts": summary.get("sample_counts"),
            "pairing_stats": summary.get("pairing_stats"),
            "reports_dir": str(reports_dir),
        }

    @task.external_python(python=AIRFLOW_PYTHON, task_id="classification_training")
    def classification_training_task(run_tag: str) -> Dict[str, object]:
        import logging
        import os
        from pathlib import Path
        import sys

        sys.path.insert(0, "/opt/project")
        logger = logging.getLogger("airflow.task")
        logger.info(f"Starting InceptionV3 transfer learning and MLflow model tracking for run '{run_tag}'...")

        project_dir = Path("/opt/project")
        data_base = project_dir / "data"
        processed_dir = data_base / "dags" / run_tag / "processed"
        if not processed_dir.exists():
            raise FileNotFoundError(f"Run-isolated processed data not found: {processed_dir}")
        model_dir = project_dir / "model" / "dags" / run_tag / "classifier"
        reports_dir = project_dir / "reports" / "dags" / run_tag / "classifier"
        model_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        from src.classification_training import pipeline as run_training

        summary = run_training(
            processed_dir=str(processed_dir),
            model_dir=str(model_dir),
            reports_dir=str(reports_dir),
            tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
            experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "BrainScanV2"),
            require_gpu=True,
        )
        logger.info(f"Classification training finished. Registered runs: {len(summary.get('registered_runs', []))}")
        return {
            "status": summary.get("status"),
            "gpus": summary.get("gpus"),
            "runs_count": len(summary.get("registered_runs", [])),
            "model_dir": str(model_dir),
            "reports_dir": str(reports_dir),
        }

    @task.external_python(python=AIRFLOW_PYTHON, task_id="classification_evaluation")
    def classification_evaluation_task(run_tag: str) -> Dict[str, object]:
        import logging
        import os
        from pathlib import Path
        import shutil
        import sys

        sys.path.insert(0, "/opt/project")
        logger = logging.getLogger("airflow.task")
        logger.info(f"Evaluating classification candidate checkpoints and selecting champion for run '{run_tag}'...")

        project_dir = Path("/opt/project")
        data_base = project_dir / "data"
        processed_dir = data_base / "dags" / run_tag / "processed"
        if not processed_dir.exists():
            raise FileNotFoundError(f"Run-isolated processed data not found: {processed_dir}")
        model_dir = project_dir / "model" / "dags" / run_tag / "classifier"
        reports_dir = project_dir / "reports" / "dags" / run_tag / "classifier"
        model_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        from src.classification_evaluation import pipeline as run_evaluation

        summary = run_evaluation(
            processed_dir=str(processed_dir),
            model_dir=str(model_dir),
            reports_dir=str(reports_dir),
            tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
        )

        champion_file = model_dir / "production" / "brainscan_inceptionv3_champion.keras"
        meta_file = model_dir / "production" / "production_metadata.json"

        logger.info(f"Champion selected: {summary.get('champion')} with version {summary.get('assigned_version')}")
        return {
            "status": summary.get("status"),
            "champion": summary.get("champion"),
            "champion_key": summary.get("champion_key"),
            "champion_mlflow_name": summary.get("champion_mlflow_name"),
            "assigned_version": summary.get("assigned_version"),
            "champion_metrics": summary.get("champion_metrics"),
            "model_dir": str(model_dir),
            "reports_dir": str(reports_dir),
            "champion_file": str(champion_file),
            "meta_file": str(meta_file),
        }

    @task.external_python(python=AIRFLOW_PYTHON, task_id="yolo_data_preparation")
    def yolo_data_preparation_task(run_tag: str) -> Dict[str, object]:
        import logging
        import os
        from pathlib import Path
        import shutil
        import sys

        sys.path.insert(0, "/opt/project")
        logger = logging.getLogger("airflow.task")
        logger.info(f"Preparing and validating YOLOv8 formatted detection dataset for run '{run_tag}'...")

        project_dir = Path("/opt/project")
        data_base = project_dir / "data"
        run_data_yolo = data_base / "dags" / run_tag / "yolo"
        run_data_yolo.mkdir(parents=True, exist_ok=True)

        from src.yolo_data_preparation import pipeline as run_yolo_prep

        summary = run_yolo_prep(
            train_source_dir=str(data_base / "Train"),
            val_source_dir=str(data_base / "Val"),
            dest_yolo_dir=str(run_data_yolo),
        )

        logger.info(f"YOLO data preparation completed for run '{run_tag}'. Staged pairs: {summary.get('staged_counts')}")
        return {
            "status": summary.get("status"),
            "matched_count": summary.get("matched_count"),
            "validated_count": summary.get("validated_count"),
            "staged_counts": summary.get("staged_counts"),
            "yaml_path": summary.get("yaml_path"),
            "data_yolo_dir": str(run_data_yolo),
        }

    @task.external_python(python=AIRFLOW_PYTHON, task_id="yolo_model_training")
    def yolo_model_training_task(run_tag: str) -> Dict[str, object]:
        import logging
        import os
        from pathlib import Path
        import shutil
        import sys

        sys.path.insert(0, "/opt/project")
        logger = logging.getLogger("airflow.task")
        logger.info(f"Training and evaluating YOLOv8 detector for run '{run_tag}'...")

        project_dir = Path("/opt/project")
        data_base = project_dir / "data"
        run_data_yolo = data_base / "dags" / run_tag / "yolo"

        if not (run_data_yolo / "data.yaml").exists() or not (run_data_yolo / "images" / "val").exists():
            raise FileNotFoundError(
                f"Run-isolated YOLO data not found at {run_data_yolo}. "
                "Ensure yolo_data_preparation_task completed successfully before yolo_model_training_task."
            )
        yaml_path = run_data_yolo / "data.yaml" 

        model_dir = project_dir / "model" / "dags" / run_tag / "yolo"
        reports_dir = project_dir / "reports" / "dags" / run_tag / "yolo"
        model_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        from src.yolo_model_training import pipeline as run_yolo_training

        summary = run_yolo_training(
            data_yaml_path=str(yaml_path),
            model_output_dir=str(model_dir),
            reports_dir=str(reports_dir),
            tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
            experiment_name=os.getenv("MLFLOW_YOLO_EXPERIMENT_NAME", "BrainScan-YOLOv8-Detection"),
            require_gpu=True,
        )

        yolo_best_file = model_dir / "best.pt"
        yolo_meta_file = model_dir / "model_metadata.json"

        registered_version = summary.get("registered_version")
        registered_model_name = summary.get("registered_model_name")
        logger.info(
            f"YOLO candidate registered as version {registered_version} under '{registered_model_name}'. "
            f"Candidate is retained in registry without automatic production promotion."
        )
        return {
            "status": summary.get("status"),
            "device": summary.get("device"),
            "registered_model_name": registered_model_name,
            "registered_version": registered_version,
            "production_promoted": False,
            "test_metrics": summary.get("test_metrics"),
            "model_dir": str(model_dir),
            "reports_dir": str(reports_dir),
            "best_file": str(yolo_best_file),
            "meta_file": str(yolo_meta_file),
        }

    @task.external_python(python=AIRFLOW_PYTHON, task_id="pipeline_summary_and_verification")
    def pipeline_summary_task(
        run_tag: str,
        classification_result: Dict[str, object],
        yolo_result: Dict[str, object],
    ) -> Dict[str, object]:
        import logging
        from pathlib import Path
        import sys

        sys.path.insert(0, "/opt/project")
        logger = logging.getLogger("airflow.task")
        logger.info(f"Verifying all pipeline artifacts and MLflow references for run '{run_tag}'...")

        project_dir = Path("/opt/project")
        data_classifier = project_dir / "data" / "dags" / run_tag / "classifier"
        data_yolo = project_dir / "data" / "dags" / run_tag / "yolo"
        data_processed = project_dir / "data" / "dags" / run_tag / "processed"
        model_classifier = project_dir / "model" / "dags" / run_tag / "classifier"
        model_yolo = project_dir / "model" / "dags" / run_tag / "yolo"
        reports_classifier = project_dir / "reports" / "dags" / run_tag / "classifier"
        reports_yolo = project_dir / "reports" / "dags" / run_tag / "yolo"
        yolo_model_file = model_yolo / "best.pt"
        yolo_meta_file = model_yolo / "model_metadata.json"

        candidates_meta_file = model_classifier / "classification_candidates_metadata.json"
        val_comparison_csv = reports_classifier / "validation_model_comparison_metrics.csv"

        champion_model_file = model_classifier / "production" / "brainscan_inceptionv3_champion.keras"
        classification_meta_file = model_classifier / "production" / "production_metadata.json"

        cls_promoted = (
            champion_model_file.exists()
            or classification_result.get("status") == "success"
            or classification_result.get("promotion_status") == "promoted"
            or bool(classification_result.get("assigned_version"))
        )

        required_run_files = [
            yolo_model_file,
            yolo_meta_file,
            candidates_meta_file,
            val_comparison_csv,
        ]

        if cls_promoted:
            required_run_files.extend([
                champion_model_file,
                classification_meta_file,
            ])

        missing_artifacts = [str(p) for p in required_run_files if not p.exists()]
        if missing_artifacts:
            error_msg = f"Pipeline verification failed for {run_tag}. Missing artifacts: {missing_artifacts}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        logger.info(f"Pipeline verification succeeded for '{run_tag}'. All run-isolated artifacts and global models are present.")
        return {
            "status": "success",
            "run_tag": run_tag,
            "classification_champion": classification_result.get("champion"),
            "classification_champion_version": classification_result.get("assigned_version"),
            "yolo_detector": yolo_result.get("registered_model_name"),
            "yolo_detector_version": yolo_result.get("registered_version"),
            "run_directories": {
                "data_classifier": str(data_classifier),
                "data_yolo": str(data_yolo),
                "data_processed": str(data_processed),
                "reports_classifier": str(reports_classifier),
                "reports_yolo": str(reports_yolo),
                "model_classifier": str(model_classifier),
                "model_yolo": str(model_yolo),
            },
            "verified_artifacts": [str(p) for p in required_run_files],
        }

    init_step = init_run_directories_task()
    run_tag_ref = init_step["run_tag"]

    t1_class_prep = classification_data_preprocessing_task(run_tag=run_tag_ref)
    t2_class_eda = classification_eda_task(run_tag=run_tag_ref)
    t3_class_train = classification_training_task(run_tag=run_tag_ref)
    t4_class_eval = classification_evaluation_task(run_tag=run_tag_ref)

    t5_yolo_prep = yolo_data_preparation_task(run_tag=run_tag_ref)
    t6_yolo_train = yolo_model_training_task(run_tag=run_tag_ref)

    init_step >> t1_class_prep
    init_step >> t5_yolo_prep

    t1_class_prep >> t2_class_eda
    t1_class_prep >> t3_class_train
    t3_class_train >> t4_class_eval

    t5_yolo_prep >> t6_yolo_train
    t4_class_eval >> t6_yolo_train

    t7_summary = pipeline_summary_task(
        run_tag=run_tag_ref,
        classification_result=t4_class_eval,
        yolo_result=t6_yolo_train,
    )


pipeline_dag = brainscan_training_pipeline()
