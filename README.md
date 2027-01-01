# 🧠 BrainScan V2 — Clinical AI Intelligence Platform

> **Dual-Engine Deep Learning Suite for Brain Tumour Classification & Localization — MedTech Maroc**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.16+](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![YOLOv8 Ultralytics](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-2.15+-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Apache Airflow](https://img.shields.io/badge/Apache%20Airflow-2.10+-017CEE?logo=apacheairflow&logoColor=white)](https://airflow.apache.org/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

---

## ⚠️ Important Clinical Disclaimer

> **BrainScan V2 is a research prototype and clinical decision-support tool.**  
> It is **not** an autonomous diagnostic system and must **not** be used as the sole basis for clinical decisions. All AI-generated classifications, lesion bounding boxes, and probability distributions must be verified by a licensed radiologist or medical specialist.

---

## 1. Project Overview

**BrainScan V2** is an end-to-end biomedical intelligence platform engineered to assist clinical radiologists and neuro-oncologists in rapid, standardized interpretation of brain Magnetic Resonance Imaging (MRI) scans.

Addressing the diagnostic challenge of differentiating clinically distinct intracranial neoplasms, BrainScan V2 implements a **Dual-Engine Deep Learning Architecture**:
1. **Classification Engine (InceptionV3 Transfer Learning)**: Evaluates full axial MRI scans to differentiate healthy scans from three prevalent intracranial tumor types: **Glioma**, **Meningioma**, and **Pituitary Tumour**.
2. **Detection & Localization Engine (Ultralytics YOLOv8n)**: Regresses spatial bounding box coordinates around primary neoplastic lesions, quantifying lesion boundary confidence and spatial distribution.

The complete system is wrapped in a production-grade MLOps architecture featuring automated data pipelines, continuous experiment tracking with MLflow, scheduled weekly Apache Airflow orchestration, a high-throughput FastAPI REST serving gateway, and an interactive Streamlit clinical dashboard.

---

## 2. Problem Statement

Manual diagnosis of brain tumors from MRI slices is time-intensive, cognitively demanding, and subject to inter-observer variability, particularly in emergency triage and understaffed neuro-radiology facilities:
- **Gliomas** represent the most common primary brain malignancies, requiring rapid identification for urgent neurosurgical resection.
- **Meningiomas**, typically extra-axial and benign, can mimic aggressive neoplasms depending on skull base proximity.
- **Pituitary Tumours** present subtle sellar and parasellar structural changes with distinct endocrine implications.
- **No Tumour (Normal Scans)** must be triaged accurately to minimize patient anxiety and prevent unnecessary interventions.

BrainScan V2 provides a deterministic, automated decision-support pipeline that correlates whole-scan diagnostic probability with localized spatial bounding boxes in sub-second inference time.

---

## 3. Platform Capabilities & Features

### Core Machine Learning Capabilities
- **Dual-Engine Deep Learning**: Synergistic pairing of CNN classification (InceptionV3) with single-stage object detection (YOLOv8n).
- **Two-Phase Transfer Learning**: Feature extraction (frozen backbone, dense classification head) followed by fine-tuning (top Inception blocks unfrozen, lr=1e-5) with inverse-frequency class weighting.
- **Lesion Localization**: Automated normalized coordinate regression `[x_center, y_center, width, height]` with dynamic confidence thresholding.
- **Rigorous Data Quality Auditing**: Cryptographic MD5 checksum image deduplication, corrupt file pruning, and stratified 70/15/15 train/val/test splitting.

### MLOps & Production Engineering
- **Run-Isolated File Architecture**: Strict containment of all run data, checkpoints, and reports under `data/<env>/<run-id>/`, `models/<env>/<run-id>/`, and `reports/<env>/<run-id>/` (preventing cross-run collisions).
- **MLflow Model Registry Governance**: Centralized experiment tracking, parameter logging, and automated promotion of top validation models to the `@Production` alias.
- **Airflow Orchestration**: Modular weekly DAG (`brainscan_training_pipeline.py`) orchestrating ingestion, preprocessing, training, evaluation, champion staging, and summary generation.
- **Hot-Reload Serving**: FastAPI gateway supporting runtime zero-downtime model weight reloading via `/models/reload`.
- **Clinical Dashboard Suite**: Streamlit web interface featuring 5 distinct workspace views, dark clinical palette, and real-time backend health monitoring.

---

## 4. Technology Stack

| Layer | Technologies & Frameworks |
|---|---|
| **Deep Learning Backbones** | TensorFlow 2.16+, Keras 3+, Ultralytics YOLOv8, PyTorch |
| **Data & Scientific Computing** | NumPy, Pandas, Scikit-Learn, OpenCV (headless), Pillow |
| **API & Backend Serving** | FastAPI, Uvicorn, Pydantic v2, Python Requests |
| **Clinical Web Dashboard** | Streamlit, Altair / Plotly, Custom Clinical Dark Theme CSS |
| **MLOps & Registry** | MLflow 2.15+, SQLite Tracking Store, Local Artifact Server |
| **Workflow Orchestration** | Apache Airflow 2.10+ (LocalExecutor / ExternalPythonOperator) |
| **Infrastructure & DevOps** | Docker, Docker Compose, Bash, Multi-stage Container Builds |

---

## 5. Project Directory Structure

```text
BrainScanV2/
├── .dockerignore                     # Docker build exclusion rules
├── .env.example                      # Documented environment variable template
├── .gitignore                        # Comprehensive repository exclusion rules
├── docker-compose.yml                # Multi-service stack orchestration (MLflow, Airflow, App)
├── README.md                         # Platform documentation
├── tasks.csv                         # Jira Kanban task tracking deliverable (uncommitted)
│
├── api/                              # FastAPI REST Serving Gateway
│   ├── __init__.py
│   └── main.py                       # Dual-engine endpoints, lifespan loader, hot reload
│
├── app/                              # Streamlit Clinical Dashboard
│   ├── __init__.py
│   └── main.py                       # Clinical UI, metrics visualizers, inference workflows
│
├── dags/                             # Apache Airflow Orchestration Workflows
│   ├── .airflowignore                # Airflow scanner optimization
│   ├── brainscan_pipeline.py         # Legacy pipeline entrypoint stub
│   └── brainscan_training_pipeline.py# Weekly automated dual-engine training DAG
│
├── docker/                           # Container definitions
│   ├── airflow/Dockerfile            # Custom Airflow 2.10 image with virtualenv
│   ├── app/Dockerfile                # Unified FastAPI + Streamlit supervisor container
│   └── mlflow/Dockerfile             # Standalone MLflow tracking server container
│
├── notebooks/                        # Standardized Research & Prototyping Notebooks
│   ├── 01_data_loading_preprocessing.ipynb # Ingestion, MD5 deduplication, splitting
│   ├── 02_eda_visualization.ipynb         # Class balance, sample galleries, YOLO audit
│   ├── 03_model_training.ipynb            # InceptionV3 transfer learning & fine-tuning
│   ├── 04_evaluation.ipynb                # Champion validation comparison & test metrics
│   ├── 05_yolo_data_preparation.ipynb     # YOLO bounding-box parsing, staging, data.yaml
│   └── 06_yolo_model_training.ipynb       # YOLOv8n detector training & evaluation
│
├── requirements/                     # Scoped dependency requirements
│   ├── airflow/requirements.txt      # Airflow runtime dependencies
│   ├── app/requirements.txt          # API and Streamlit application dependencies
│   └── mlflow/requirements.txt       # MLflow tracking server dependencies
│
├── src/                              # Core Production Python Modules
│   ├── __init__.py
│   ├── classification_evaluation.py  # Model catalog resolver, metric calculations, champion staging
│   ├── classification_training.py    # Two-phase InceptionV3 training orchestrator
│   ├── data_loading_preprocessing.py # Validation, deduplication, stratified splits, normalisation
│   ├── eda_visualization.py          # Class distribution, pixel histograms, class weights
│   ├── notebook_run_utils.py         # Atomic run-tag generator and artifact path resolver
│   ├── yolo_data_preparation.py      # Bounding-box validation, split staging, data.yaml writer
│   └── yolo_model_training.py        # YOLOv8n training, test evaluation, MLflow registration
│
├── data/                             # Dataset Root (Run-Isolated)
│   ├── README.md                     # Dataset source instructions and attribution
│   ├── dags/dag-N/                   # Staged dataset splits generated by Airflow runs
│   └── notebooks/run-N/              # Staged dataset splits generated by Notebook runs
│
├── model/                            # Model Checkpoints & Production Weights (models -> model)
│   ├── dags/dag-N/classifier/production/ # Production InceptionV3 weights & metadata
│   └── notebooks/run-N/              # Candidate InceptionV3 and YOLOv8 checkpoints
│
└── reports/                          # Evaluation Deliverables & Training Plots
    ├── dags/dag-N/                   # Evaluation curves, confusion matrices, metrics CSVs
    └── notebooks/run-N/              # Research plots, test metrics JSONs, PR curves
```

---

## 6. Dataset Requirements & Layout

The classification and localization datasets utilize axial T1-weighted contrast-enhanced brain MRI images across four balanced diagnostic categories:

```text
data/
├── Train/
│   ├── glioma/        (*.jpg, *.png)
│   ├── meningioma/    (*.jpg, *.png)
│   ├── notumor/       (*.jpg, *.png)
│   └── pituitary/     (*.jpg, *.png)
└── Val/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

### Bounding Box Annotations
For lesion localization (YOLO engine), each annotated MRI image is paired with a matching `.txt` label file containing normalized bounding box coordinates:
```text
<class_id> <x_center> <y_center> <width> <height>
```
- `<class_id>`: `0` representing intracranial neoplastic lesion (`tumor`).
- All coordinates are normalized to the range `[0.0, 1.0]`.

---

## 7. Environment Configuration

Copy the documented environment template to create your local runtime configuration:

```bash
cp .env.example .env
```

Key environment parameters:
```ini
# MLflow Tracking
MLFLOW_TRACKING_URI=http://mlflow:5000
MLFLOW_ARTIFACT_ROOT=/mlartifacts

# Airflow Configuration
AIRFLOW_UID=50000
AIRFLOW_PROJ_DIR=/home/badr-eddine-slaoui/Documents/BrainScanV2
_AIRFLOW_WWW_USER_USERNAME=airflow
_AIRFLOW_WWW_USER_PASSWORD=airflow

# Gateway URLs
FASTAPI_PORT=8000
STREAMLIT_PORT=8501
API_URL=http://localhost:8000
```

---

## 8. Installation & Setup

### Option A — Full Stack via Docker Compose (Recommended)

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Badr-Eddine-Slaoui/BrainScanV2.git
   cd BrainScanV2
   ```

2. **Configure environment**:
   ```bash
   cp .env.example .env
   ```

3. **Launch the platform stack**:
   ```bash
   docker compose up -d --build
   ```

4. **Access Platform Services**:
   - 🌐 **Streamlit Clinical UI**: [http://localhost:8501](http://localhost:8501)
   - 🚀 **FastAPI Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
   - 📊 **MLflow Tracking Server**: [http://localhost:5001](http://localhost:5001)
   - ⏱️ **Airflow Webserver**: [http://localhost:8080](http://localhost:8080) (User/Pass: `airflow` / `airflow`)

### Option B — Local Development Environment

1. **Create and activate Python 3.11 virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install application dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements/app/requirements.txt
   ```

3. **Start the FastAPI serving gateway**:
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
   ```

4. **In a separate terminal, launch the Streamlit clinical app**:
   ```bash
   streamlit run app/main.py --server.port 8501
   ```

---

## 9. Model Architectures & Performance Metrics

### InceptionV3 Classification Champion
- **Backbone**: Pretrained ImageNet InceptionV3 (input shape `[224, 224, 3]`).
- **Classification Head**: `GlobalAveragePooling2D` -> `Dropout(0.4)` -> `Dense(256, activation='relu')` -> `Dense(4, activation='softmax')`.
- **Training Strategy**: Two-phase transfer learning with Adam optimizer and class weights.
- **Held-out Test Split Performance**:
  - **Overall Test Accuracy**: **99.30%**
  - **Macro Precision**: **99.30%**
  - **Macro Recall**: **99.30%**
  - **Macro F1-Score**: **0.9930**
  - **Model Registry Status**: Promoted to `@Production` alias in MLflow.

### YOLOv8n Lesion Localization Detector
- **Architecture**: Ultralytics YOLOv8 nano detector optimized for high-throughput biomedical bounding box regression.
- **Input Dimensions**: `[244, 244, 3]` px.
- **Held-out Test Split Performance**:
  - **mAP @ 0.50**: **94.13%**
  - **mAP @ [0.50:0.95]**: **64.77%**
  - **Box Precision**: **95.13%**
  - **Lesion Coverage (Recall)**: **90.79%**
  - **Model Registry Status**: Promoted to `@Production` alias in MLflow (`BrainScan_YOLOv8_Detection`).

---

## 10. REST API Serving Endpoints

The FastAPI gateway (`api/main.py`) exposes strict, type-safe endpoints:

### Prediction & Inference
- `POST /predict/classification`: Upload an MRI image (multipart/form-data) to receive predicted tumor class, confidence score, and complete 4-class probability distribution.
- `POST /predict/detection`: Upload an MRI image and specify an optional `conf_threshold` to receive regressed bounding boxes and base64-encoded visual overlay.
- `POST /classify`: Alias for classification endpoint.
- `POST /detect`: Alias for detection endpoint.

### System Diagnostics & Lifecycle
- `GET /health`: Returns service health status, serving model flags, active versions, and execution latency.
- `GET /ready`: Kubernetes readiness check verifying models are loaded in memory.
- `GET /model-info`: Returns active champion version, test accuracy, precision, and registration metadata.
- `POST /models/reload`: Force-refreshes in-memory weights from production disk/MLflow registry without server downtime.

---

## 11. Streamlit Clinical Platform Interface

The Streamlit application (`app/main.py`) provides an interactive clinical workstation organized into 5 dedicated workspace areas:

1. **🌐 System Overview & Architecture**: Real-time status monitoring, health badges, MLflow registry governance, and dual-engine architecture visualization.
2. **🔬 Classifier Insights & Metrics**: Comprehensive held-out evaluation reports, comparative validation tables, InceptionV3 training curves, and interactive confusion matrices.
3. **📍 YOLOv8 Detection Insights**: Object detection metrics (mAP50, mAP50-95, precision, recall), Precision-Recall curves, F1-confidence curves, and validation batch prediction overlays.
4. **🧠 Scan Classification (Inference)**: Radiologist MRI scan upload workspace with real-time class probability breakdown bar charts and diagnostic severity indicators.
5. **🎯 Tumor Detection & Localization (Inference)**: Real-time lesion localization with interactive confidence threshold slider, bounding box coordinates, and visual lesion overlays.

---

## 12. Artifact Containment & Filesystem Governance

To ensure reproducibility across autonomous DAG runs and interactive research notebooks, BrainScan V2 follows strict run isolation:

- **Staged Dataset Splits**:
  - `data/notebooks/run-N/processed/` — Arrays `X_train.npy`, `y_train.npy`, etc.
  - `data/notebooks/run-N/yolo/` — Staged YOLO `train/`, `val/`, `test/` splits and `data.yaml`.
  - `data/dags/dag-N/processed/` — Airflow pipeline dataset splits.
- **Model Checkpoints**:
  - `models/notebooks/run-N/classifier/` — Intermediate InceptionV3 weights.
  - `models/notebooks/run-N/classifier/production/` — Serving weights & metadata.
  - `models/dags/dag-N/classifier/production/` — Airflow champion weights.
- **Evaluation Reports & Visualizations**:
  - `reports/notebooks/run-N/classifier/` — Classification learning curves, confusion matrices.
  - `reports/notebooks/run-N/yolo/` — Detection PR curves, F1 curves, confusion matrices.
  - `reports/dags/dag-N/` — Automated Airflow execution deliverables.

---

## 13. Troubleshooting & Frequently Asked Questions

### 1. Model Checkpoint Not Found on Gateway Startup
- **Symptom**: `/health` reports `classification_loaded: false` or `service_ready: false`.
- **Resolution**: Ensure either `models/dags/dag-1/classifier/production/` contains model weights and `production_metadata.json`, or the MLflow tracking server is reachable at `http://mlflow:5000` with models registered under the `Production` alias. Click **🔄 Reload Models** in the Streamlit sidebar.

### 2. Streamlit Cannot Reach the API Gateway
- **Symptom**: Status badge displays `■ Offline • API Unreachable`.
- **Resolution**: Verify the FastAPI gateway is running (`curl http://localhost:8000/health`). Confirm the `API_URL` environment variable matches the backend address (`http://localhost:8000` for local runs, `http://app:8000` inside Docker).

### 3. Airflow Task Execution Permissions
- **Symptom**: Airflow tasks fail when writing to `reports/dags/` or `data/dags/`.
- **Resolution**: Ensure `AIRFLOW_UID=50000` matches host volume permissions or grant write access to the host repository directory (`chmod -R 775 reports/ data/ models/`).

---

## 14. License & Research Attribution

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.

Developed for research and educational advancement in Moroccan MedTech. Datasets utilized are credited to open-access clinical neuro-imaging repositories (Kaggle Brain Tumor MRI Dataset, Br35H).

## Engineering skills and validation

- InceptionV3 transfer learning, training callbacks and class weighting.
- Ultralytics object detection and MLflow PyFunc model packaging.
- The application manifest pins TensorFlow CPU 2.20.0 and MLflow 3.17.1. GPU training needs a compatible separate environment.
- Experimental metrics do not establish clinical validity; independent external validation and patient-level leakage checks are necessary.
