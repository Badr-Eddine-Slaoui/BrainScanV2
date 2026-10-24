import base64
import csv
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("API_URL", os.getenv("FASTAPI_URL", "http://fastapi:8000"))
REQUEST_TIMEOUT = 30

CLASS_COLORS = {
    "Glioma": "#f43f5e",
    "Meningioma": "#0ea5e9",
    "No Tumor": "#10b981",
    "Pituitary": "#f59e0b",
}
DEFAULT_COLOR = "#8b5cf6"

st.set_page_config(
    page_title="BrainScan V2 — Clinical AI Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #090d16;
    color: #e2e8f0;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1120 0%, #0f172a 100%);
    border-right: 1px solid #1e293b;
}

.brand-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f2b48 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 24px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
}

.brand-header h1 {
    color: #38bdf8;
    font-size: 2.2rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
}

.brand-header p {
    color: #94a3b8;
    margin: 8px 0 0;
    font-size: 0.98rem;
    line-height: 1.5;
}

.section-header {
    border-bottom: 1px solid #1e293b;
    padding-bottom: 12px;
    margin: 24px 0 18px 0;
}

.section-header h2 {
    color: #f8fafc;
    font-size: 1.5rem;
    font-weight: 700;
    margin: 0;
}

.section-header p {
    color: #64748b;
    margin: 4px 0 0 0;
    font-size: 0.88rem;
}

.card-panel {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
}

.metric-card {
    background: linear-gradient(135deg, #131d31 0%, #0f172a 100%);
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
}

.metric-label {
    color: #64748b;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}

.metric-value {
    color: #f8fafc;
    font-size: 1.7rem;
    font-weight: 800;
    margin: 6px 0 2px;
}

.metric-sub {
    color: #06b6d4;
    font-size: 0.8rem;
    font-weight: 500;
}

.result-card {
    background: linear-gradient(135deg, #131d31 0%, #0f172a 100%);
    border-radius: 14px;
    padding: 24px;
    border-left: 6px solid;
    margin: 16px 0;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
}

.status-badge-online {
    color: #10b981;
    font-weight: 600;
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.3);
    padding: 6px 12px;
    border-radius: 8px;
    display: inline-block;
    font-size: 0.82rem;
}

.status-badge-offline {
    color: #ef4444;
    font-weight: 600;
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.3);
    padding: 6px 12px;
    border-radius: 8px;
    display: inline-block;
    font-size: 0.82rem;
}

.status-badge-degraded {
    color: #f59e0b;
    font-weight: 600;
    background: rgba(245, 158, 11, 0.15);
    border: 1px solid rgba(245, 158, 11, 0.3);
    padding: 6px 12px;
    border-radius: 8px;
    display: inline-block;
    font-size: 0.82rem;
}

.info-banner {
    background: rgba(6, 182, 212, 0.1);
    border: 1px solid rgba(6, 182, 212, 0.3);
    border-radius: 10px;
    padding: 14px 18px;
    color: #67e8f9;
    font-size: 0.9rem;
    margin-bottom: 20px;
    line-height: 1.5;
}

.detection-item {
    background: #131d31;
    border-left: 4px solid;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.2);
}

.threshold-badge {
    background: rgba(6, 182, 212, 0.15);
    border: 1px solid #06b6d4;
    color: #38bdf8;
    padding: 6px 14px;
    border-radius: 8px;
    font-size: 0.92rem;
    font-weight: 600;
    display: inline-block;
}
</style>
""", unsafe_allow_html=True)


def find_artifact_file(base_pattern: str, filename: str) -> Optional[Path]:
    search_roots = [
        Path.cwd().resolve(),
        Path(__file__).resolve().parent.parent,
        Path("/opt/project"),
    ]
    for root in search_roots:
        if not root.exists():
            continue
        try:
            matches = sorted(root.glob(base_pattern), key=lambda p: str(p), reverse=True)
            for m in matches:
                # Direct file match
                if m.is_file() and m.name == filename:
                    return m
                if m.is_dir():
                    # Direct child
                    candidate = m / filename
                    if candidate.is_file():
                        return candidate
                    # Recurse into subdirectories (e.g. yolov8n_test_eval/BoxPR_curve.png)
                    sub_matches = sorted(m.glob(f"**/{filename}"), key=lambda p: str(p), reverse=True)
                    if sub_matches:
                        return sub_matches[0]
        except Exception:
            continue
    return None


def load_json_artifact(base_pattern: str, filename: str) -> Optional[Dict[str, Any]]:
    path = find_artifact_file(base_pattern, filename)
    if path and path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def load_yolo_metadata() -> Optional[Dict[str, Any]]:
    search_roots = [
        Path.cwd().resolve(),
        Path(__file__).resolve().parent.parent,
        Path("/opt/project"),
    ]
    all_candidates = []
    for root in search_roots:
        if not root.exists():
            continue
        try:
            for m in root.glob("model/**/yolo"):
                candidate = m / "model_metadata.json"
                if candidate.is_file():
                    all_candidates.append(candidate)
        except Exception:
            continue

    registered_candidates = []
    unregistered_candidates = []
    for p in all_candidates:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            ver = data.get("mlflow_registered_version")
            model_name = data.get("mlflow_registered_model")
            if ver is not None and str(ver).strip() not in ("", "null", "None") and model_name:
                registered_candidates.append((str(p), data))
            else:
                unregistered_candidates.append((str(p), data))
        except Exception:
            continue

    registered_candidates.sort(key=lambda x: x[0], reverse=True)
    unregistered_candidates.sort(key=lambda x: x[0], reverse=True)

    ordered = registered_candidates + unregistered_candidates
    if ordered:
        return ordered[0][1]
    return None


def load_csv_artifact(base_pattern: str, filename: str) -> Optional[List[Dict[str, str]]]:
    path = find_artifact_file(base_pattern, filename)
    if path and path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                return list(reader)
        except Exception:
            return None
    return None


def check_api_health() -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=4)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def check_api_ready() -> bool:
    try:
        resp = requests.get(f"{API_URL}/ready", timeout=4)
        return resp.status_code == 200
    except Exception:
        return False


def fetch_model_info() -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{API_URL}/model-info", timeout=4)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def call_reload_models() -> Dict[str, Any]:
    try:
        resp = requests.post(f"{API_URL}/models/reload", timeout=20)
        if resp.status_code == 200:
            return resp.json()
        error_detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type") == "application/json" else resp.text
        return {"error": f"Reload HTTP {resp.status_code}: {error_detail}"}
    except Exception as e:
        return {"error": f"Failed to connect to reload endpoint: {e}"}


def call_predict_classification(image_bytes: bytes, filename: str) -> Dict[str, Any]:
    try:
        url = f"{API_URL}/predict/classification"
        files = {"file": (filename, image_bytes, "image/jpeg")}
        resp = requests.post(url, files=files, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200:
            return resp.json()
        error_detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type") == "application/json" else resp.text
        return {"error": f"API {resp.status_code}: {error_detail}"}
    except requests.exceptions.Timeout:
        return {"error": "Classification request timed out after 30 seconds."}
    except requests.exceptions.ConnectionError:
        return {"error": f"Failed to connect to FastAPI at {API_URL}. Ensure service is running."}
    except Exception as e:
        return {"error": f"Request error: {e}"}


def call_predict_detection(image_bytes: bytes, filename: str, conf_threshold: float = 0.70) -> Dict[str, Any]:
    try:
        url = f"{API_URL}/predict/detection"
        files = {"file": (filename, image_bytes, "image/jpeg")}
        params = {"conf_threshold": float(conf_threshold)}
        resp = requests.post(url, files=files, params=params, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200:
            return resp.json()
        error_detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type") == "application/json" else resp.text
        return {"error": f"API {resp.status_code}: {error_detail}"}
    except requests.exceptions.Timeout:
        return {"error": "Detection request timed out after 30 seconds."}
    except requests.exceptions.ConnectionError:
        return {"error": f"Failed to connect to FastAPI at {API_URL}. Ensure service is running."}
    except Exception as e:
        return {"error": f"Request error: {e}"}


st.markdown("""
<div class="brand-header">
  <h1>🧠 BrainScan V2 — Clinical AI Platform</h1>
  <p>Production Medical Imaging Intelligence Suite &bull; Dual-Engine Deep Learning for Brain Tumor Classification &amp; Localization</p>
</div>
""", unsafe_allow_html=True)

