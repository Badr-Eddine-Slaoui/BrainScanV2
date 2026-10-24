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

with st.sidebar:
    st.markdown("### 🧭 Platform Navigation")
    nav_option = st.radio(
        "Select Clinical Workspace Area:",
        [
            "🌐 System Overview & Architecture",
            "🔬 Classifier Insights & Metrics",
            "📍 YOLOv8 Detection Insights",
            "🧠 Scan Classification (Inference)",
            "🎯 Tumor Detection & Localization (Inference)",
        ],
        index=0,
        key="nav_selection",
    )

    st.markdown("---")
    st.markdown("### 🖥 System Status")
    health_data = check_api_health()
    is_ready = check_api_ready()

    if health_data and is_ready and health_data.get("service_ready"):
        st.markdown('<span class="status-badge-online">● Ready &bull; Serving Models</span>', unsafe_allow_html=True)
    elif health_data:
        cls_ok = health_data.get("classification_loaded", False)
        det_ok = health_data.get("detection_loaded", False)
        if det_ok and not cls_ok:
            st.markdown('<span class="status-badge-degraded">▲ Degraded &bull; Classifier Unavailable</span>', unsafe_allow_html=True)
        elif cls_ok and not det_ok:
            st.markdown('<span class="status-badge-degraded">▲ Degraded &bull; Detector Unavailable</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-badge-degraded">▲ Degraded &bull; Models Unavailable</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge-offline">■ Offline &bull; API Unreachable</span>', unsafe_allow_html=True)

    st.caption(f"Gateway: `{API_URL}`")

    if st.button("🔄 Reload Models", use_container_width=True):
        with st.spinner("Refreshing model registry state..."):
            reload_res = call_reload_models()
        if "error" in reload_res:
            st.error(reload_res["error"])
        elif reload_res.get("status") == "refreshed":
            st.success("Models successfully reloaded.")
            st.rerun()
        elif reload_res.get("status") == "partial_success_detection_only":
            cls_err = reload_res.get("classification_refresh_error", "")
            err_msg = cls_err or "Classifier unavailable"
            st.warning(f"Reload incomplete: {err_msg}")
        elif reload_res.get("status") == "partial_success_classification_only":
            det_err = reload_res.get("detection_refresh_error", "")
            err_msg = det_err or "Detector unavailable"
            st.warning(f"Reload incomplete: {err_msg}")
        else:
            cls_err = reload_res.get("classification_refresh_error", "")
            det_err = reload_res.get("detection_refresh_error", "")
            err_msg = cls_err or det_err or "Unknown model refresh issue"
            st.warning(f"Reload incomplete: {err_msg}")

    st.markdown("---")
    st.markdown("### 🏷 Diagnostic Classes")
    for c_name, hex_c in CLASS_COLORS.items():
        st.markdown(f"<span style='color:{hex_c};font-weight:600;'>■ {c_name}</span>", unsafe_allow_html=True)


if nav_option == "🌐 System Overview & Architecture":
    st.markdown("""
    <div class="section-header">
      <h2>System Overview &amp; Architecture</h2>
      <p>Real-time status monitoring, architectural foundations, and MLflow registry governance for BrainScan V2</p>
    </div>
    """, unsafe_allow_html=True)

    model_info_data = fetch_model_info()
    cls_api_info = model_info_data.get("classification", {}) if model_info_data else {}
    det_api_info = model_info_data.get("detection", {}) if model_info_data else {}

    col_stat1, col_stat2, col_stat3 = st.columns(3)

    with col_stat1:
        st.markdown("""
        <div class="metric-card">
          <div class="metric-label">FastAPI Service Gateway</div>
        """, unsafe_allow_html=True)
        if health_data and is_ready and health_data.get("service_ready"):
            st.markdown('<div class="metric-value" style="color:#10b981;">Online</div><div class="metric-sub">HTTP 200 &bull; Ready</div>', unsafe_allow_html=True)
        elif health_data:
            st.markdown('<div class="metric-value" style="color:#10b981;">Online</div><div class="metric-sub">HTTP 200 &bull; Backend Degraded</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="metric-value" style="color:#ef4444;">Offline</div><div class="metric-sub">Connection Refused</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_stat2:
        st.markdown("""
        <div class="metric-card">
          <div class="metric-label">InceptionV3 Classification Engine</div>
        """, unsafe_allow_html=True)
        cls_status = cls_api_info.get("verification_status") or ("verified" if cls_api_info.get("verified_metadata") else ("local_checkpoint" if cls_api_info.get("loaded") else "unavailable"))
        if cls_status == "verified":
            st.markdown('<div class="metric-value" style="color:#10b981;">Verified</div><div class="metric-sub">MLflow Production Alias</div>', unsafe_allow_html=True)
        elif cls_status == "local_checkpoint":
            st.markdown('<div class="metric-value" style="color:#f59e0b;">Loaded</div><div class="metric-sub">Local Checkpoint Mode</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="metric-value" style="color:#ef4444;">Unavailable</div><div class="metric-sub">Model Not Serving</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_stat3:
        st.markdown("""
        <div class="metric-card">
          <div class="metric-label">YOLOv8 Detection Engine</div>
        """, unsafe_allow_html=True)
        det_status = det_api_info.get("verification_status") or ("verified" if det_api_info.get("verified_metadata") else ("local_checkpoint" if det_api_info.get("loaded") else "unavailable"))
        if det_status == "verified":
            st.markdown('<div class="metric-value" style="color:#10b981;">Active</div><div class="metric-sub">MLflow Production Alias</div>', unsafe_allow_html=True)
        elif det_status == "local_checkpoint":
            st.markdown('<div class="metric-value" style="color:#f59e0b;">Active (Local)</div><div class="metric-sub">Local Checkpoint Mode</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="metric-value" style="color:#ef4444;">Unavailable</div><div class="metric-sub">Model Not Serving</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)

    col_arch1, col_arch2 = st.columns(2)

    with col_arch1:
        st.markdown("""
        <div class="card-panel">
          <h3 style="color:#38bdf8;margin-top:0;">🔬 InceptionV3 Pathology Classifier</h3>
          <p style="color:#94a3b8;font-size:0.92rem;line-height:1.6;">
            <strong>Objective:</strong> Categorize whole brain MRI scans into four mutual diagnostic classes (Glioma, Meningioma, No Tumor, Pituitary).<br/>
            <strong>Architecture:</strong> Deep Transfer Learning with pre-trained GoogLeNet InceptionV3 backbone, factorized symmetric and asymmetric 7x7 convolutions, Global Average Pooling, dropout regularization, and Dense 4-unit softmax head.<br/>
            <strong>Input Format:</strong> 224 &times; 224 &times; 3 RGB tensor scaled to [-1.0, 1.0].<br/>
            <strong>Selection Logic:</strong> Strict 3-tier validation hierarchy: Max Macro F1 &rarr; Max Tumor Recall &rarr; Min Validation Loss.
          </p>
        </div>
        """, unsafe_allow_html=True)

    with col_arch2:
        st.markdown("""
        <div class="card-panel">
          <h3 style="color:#38bdf8;margin-top:0;">📍 YOLOv8 Lesion Localization</h3>
          <p style="color:#94a3b8;font-size:0.92rem;line-height:1.6;">
            <strong>Objective:</strong> Detect tumor boundaries and pinpoint exact anatomical coordinates with oriented bounding boxes.<br/>
            <strong>Architecture:</strong> Single-stage YOLOv8 Nano convolutional network featuring a CSPDarknet53 backbone, PANet neck, and anchor-free decoupled head for regression and classification.<br/>
            <strong>Input Format:</strong> 244 &times; 244 &times; 3 RGB tensor.<br/>
            <strong>Inference Parameter:</strong> Tunable confidence threshold &tau; applied during inference for filtering false proposals.
          </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card-panel">
      <h3 style="color:#f8fafc;margin-top:0;">📋 End-to-End MLOps Pipeline &amp; Model Governance</h3>
      <p style="color:#94a3b8;font-size:0.92rem;line-height:1.6;">
        BrainScan V2 enforces rigorous production model integrity. Every registered model version is mapped directly to its exact source MLflow run ID.
        Champion models are selected based on validation performance, verified against the registry, tagged with the <code>production</code> and <code>Champion</code> aliases, and validated prior to serving.
        FastAPI verifies the production metadata against active aliases and refuses to serve mismatched versions.
      </p>
    </div>
    """, unsafe_allow_html=True)


elif nav_option == "🔬 Classifier Insights & Metrics":
    st.markdown("""
    <div class="section-header">
      <h2>InceptionV3 Classifier Insights &amp; Metrics</h2>
      <p>Verified production identity, comparative validation champion selection, and independent test metrics</p>
    </div>
    """, unsafe_allow_html=True)

    model_info_data = fetch_model_info()
    cls_api_info = model_info_data.get("classification", {}) if model_info_data else {}
    cls_status = cls_api_info.get("verification_status") or ("verified" if cls_api_info.get("verified_metadata") else ("local_checkpoint" if cls_api_info.get("loaded") else "unavailable"))
    cls_verified = (cls_status == "verified")
    cls_loaded = cls_api_info.get("loaded", False)

    if cls_verified:
        col_id1, col_id2, col_id3, col_id4 = st.columns(4)
        with col_id1:
            st.caption("Registered Model")
            st.markdown(f"**{cls_api_info.get('model_name', 'InceptionV3')}**")
        with col_id2:
            st.caption("Production Version")
            st.markdown(f"**Version {cls_api_info.get('registered_version', 'N/A')}**")
        with col_id3:
            st.caption("MLflow Source Run ID")
            st.markdown(f"`{cls_api_info.get('source_run_id', 'N/A')[:16]}...`")
        with col_id4:
            st.caption("Production Alias")
            st.markdown(f"<span class='status-badge-online'>@{cls_api_info.get('alias', 'production')}</span>", unsafe_allow_html=True)
    elif cls_loaded:
        st.info("Serving from local checkpoint fallback. MLflow production alias is not verified.")
        col_id1, col_id2, col_id3, col_id4 = st.columns(4)
        with col_id1:
            st.caption("Registered Model")
            st.markdown(f"**{cls_api_info.get('model_name', 'InceptionV3')}**")
        with col_id2:
            st.caption("Local Checkpoint Version")
            st.markdown(f"**Version {cls_api_info.get('registered_version', 'N/A')}**")
        with col_id3:
            st.caption("Source Run ID")
            st.markdown(f"`{cls_api_info.get('source_run_id', 'N/A')[:16]}...`")
        with col_id4:
            st.caption("Status")
            st.markdown("<span class='status-badge-degraded'>Local Mode</span>", unsafe_allow_html=True)
    else:
        st.warning("No verified production classifier is currently serving. The model is unavailable or authoritative production metadata is missing or incomplete.")
        col_id1, col_id2, col_id3, col_id4 = st.columns(4)
        with col_id1:
            st.caption("Target Model")
            st.markdown(f"**{cls_api_info.get('model_name') or os.getenv('MLFLOW_CLASSIFICATION_MODEL', 'BrainScan_InceptionV3_FineTuning_BestLoss')}**")
        with col_id2:
            st.caption("Production Version")
            st.markdown("**N/A**")
        with col_id3:
            st.caption("MLflow Source Run ID")
            st.markdown("`N/A`")
        with col_id4:
            st.caption("Production Alias")
            st.markdown("<span class='status-badge-offline'>@production (Unverified)</span>", unsafe_allow_html=True)

    st.markdown("#### 🎯 Validation Champion Selection Metrics")
    st.caption("Evaluated on Validation Split &bull; Selection basis: Highest Macro F1 &rarr; Highest Tumor Recall &rarr; Lowest Val Loss")

    val_m = cls_api_info.get("selection_metrics", {}) if cls_verified else {}
    if cls_verified and val_m.get("val_macro_f1") is None:
        cls_meta = load_json_artifact("model/**/production", "production_metadata.json")
        if cls_meta and cls_meta.get("selection_metrics"):
            c_sel = cls_meta.get("selection_metrics", {})
            val_m = {**c_sel, **val_m}
            if c_sel.get("val_macro_f1") is not None:
                val_m["val_macro_f1"] = c_sel["val_macro_f1"]
            if c_sel.get("val_tumor_recall") is not None:
                val_m["val_tumor_recall"] = c_sel["val_tumor_recall"]
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        val_f1_raw = val_m.get("val_macro_f1")
        val_f1_str = f"{val_f1_raw*100:.2f}%" if val_f1_raw is not None else "N/A"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Val Macro F1</div>
          <div class="metric-value">{val_f1_str}</div>
          <div class="metric-sub">Primary Criterion</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col2:
        val_rec_raw = val_m.get("val_tumor_recall")
        val_rec_str = f"{val_rec_raw*100:.2f}%" if val_rec_raw is not None else "N/A"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Val Tumor Recall</div>
          <div class="metric-value">{val_rec_str}</div>
          <div class="metric-sub">Secondary Criterion</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col3:
        val_loss_raw = val_m.get("val_loss")
        val_loss_str = f"{val_loss_raw:.4f}" if val_loss_raw is not None else "N/A"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Val Loss</div>
          <div class="metric-value">{val_loss_str}</div>
          <div class="metric-sub">Tertiary Criterion</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col4:
        val_acc_raw = val_m.get("val_accuracy")
        val_acc_str = f"{val_acc_raw*100:.2f}%" if val_acc_raw is not None else "N/A"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Val Accuracy</div>
          <div class="metric-value">{val_acc_str}</div>
          <div class="metric-sub">Validation Set</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown("#### 🧪 Independent Test Generalization Metrics")
    st.caption("Evaluated on Held-out Test Set &bull; Never seen during training or checkpoint selection")

    test_m = cls_api_info.get("test_metrics", {}) if cls_verified else {}
    if cls_verified and (not test_m or test_m.get("test_macro_f1") is None):
        cls_meta = load_json_artifact("model/**/production", "production_metadata.json")
        if cls_meta and cls_meta.get("final_test_metrics"):
            test_m = cls_meta.get("final_test_metrics", {})
    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
    with t_col1:
        t_f1_raw = test_m.get("test_macro_f1")
        t_f1_str = f"{t_f1_raw*100:.2f}%" if t_f1_raw is not None else "N/A"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Test Macro F1</div>
          <div class="metric-value">{t_f1_str}</div>
          <div class="metric-sub">Generalization</div>
        </div>
        """, unsafe_allow_html=True)
    with t_col2:
        t_rec_raw = test_m.get("test_tumor_recall")
        t_rec_str = f"{t_rec_raw*100:.2f}%" if t_rec_raw is not None else "N/A"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Test Tumor Recall</div>
          <div class="metric-value">{t_rec_str}</div>
          <div class="metric-sub">Clinical Safety</div>
        </div>
        """, unsafe_allow_html=True)
    with t_col3:
        t_acc_raw = test_m.get("test_accuracy")
        t_acc_str = f"{t_acc_raw*100:.2f}%" if t_acc_raw is not None else "N/A"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Test Accuracy</div>
          <div class="metric-value">{t_acc_str}</div>
          <div class="metric-sub">Overall Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    with t_col4:
        t_loss_raw = test_m.get("test_loss")
        t_loss_str = f"{t_loss_raw:.4f}" if t_loss_raw is not None else "N/A"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Test Loss</div>
          <div class="metric-value">{t_loss_str}</div>
          <div class="metric-sub">Cross-Entropy</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown("#### 📊 Candidate Model Comparison on Validation Set")

    comparison_data = load_csv_artifact("reports/**/classifier", "validation_model_comparison_metrics.csv")
    if comparison_data:
        st.table(comparison_data)
    else:
        st.info("Validation comparison table not found in reports.")

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown("#### 🖼 Evaluation Visualizations &amp; Learning Dynamics")

    conf_matrix_img = find_artifact_file("reports/**/classifier", "champion_test_confusion_matrix.png")
    if not conf_matrix_img:
        conf_matrix_img = find_artifact_file("reports/**/classifier", "validation_comparative_confusion_matrices.png")

    curves_img = find_artifact_file("reports/**/classifier", "learning_curves_all_phases.png")
    if not curves_img:
        curves_img = find_artifact_file("reports/**/classifier", "learning_curves_fine_tuning.png")

    col_img1, col_img2 = st.columns(2)
    with col_img1:
        if conf_matrix_img:
            st.image(str(conf_matrix_img), caption="Test Set Confusion Matrix", use_container_width=True)
        else:
            st.info("Confusion matrix image not available in current reports.")

    with col_img2:
        if curves_img:
            st.image(str(curves_img), caption="Classifier Learning Curves Across Phases", use_container_width=True)
        else:
            st.info("Learning curves artifact not available in current reports.")


elif nav_option == "📍 YOLOv8 Detection Insights":
    st.markdown("""
    <div class="section-header">
      <h2>YOLOv8 Detection Insights &amp; Metrics</h2>
      <p>Tumor boundary regression metrics, precision-recall trade-offs, and training artifacts</p>
    </div>
    """, unsafe_allow_html=True)

    model_info_data = fetch_model_info()
    det_api_info = model_info_data.get("detection", {}) if model_info_data else {}
    det_loaded = det_api_info.get("loaded", False)
    det_status = det_api_info.get("verification_status") or ("verified" if det_api_info.get("verified_metadata") else ("local_checkpoint" if det_loaded else "unavailable"))
    det_verified = (det_status == "verified")

    det_model_name = det_api_info.get("model_name") or "BrainScan_YOLOv8_Detection"
    det_ver = det_api_info.get("registered_version") or ""
    det_ver_str = f"Version {det_ver}" if det_ver else "N/A"
    det_run_id = det_api_info.get("source_run_id") or ""
    det_run_str = f"`{det_run_id[:16]}...`" if det_run_id else "`N/A`"
    det_arch = det_api_info.get("architecture") or "yolov8n"
    det_input_size = det_api_info.get("input_size")
    det_input_size_str = f"{det_input_size} px" if det_input_size else "N/A"

    if not det_loaded:
        st.warning("YOLOv8 detection model is currently not loaded or available from MLflow registry.")

    y_col1, y_col2, y_col3, y_col4 = st.columns(4)
    with y_col1:
        st.caption("Model Architecture")
        st.markdown(f"**{det_arch} (Ultralytics)**")
    with y_col2:
        st.caption("Registered Model")
        st.markdown(f"**{det_model_name}**")
    with y_col3:
        st.caption("Serving Version")
        st.markdown(f"**{det_ver_str}**")
    with y_col4:
        st.caption("Input Dimensions")
        st.markdown(f"**{det_input_size_str}**")

    st.markdown("#### 🎯 Held-out Test Set Detection Metrics")
    st.caption("Training run evaluation metrics from reports artifact (IoU = 0.50, mAP [0.50:0.95])")

    yolo_metrics = load_json_artifact("reports/**/yolo", "yolo_test_metrics.json")

    if yolo_metrics:
        ym_col1, ym_col2, ym_col3, ym_col4 = st.columns(4)
        with ym_col1:
            map50_raw = yolo_metrics.get("test_mAP50") or yolo_metrics.get("test_map50")
            map50_str = f"{map50_raw*100:.2f}%" if map50_raw is not None else "N/A"
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">mAP @ 0.50</div>
              <div class="metric-value">{map50_str}</div>
              <div class="metric-sub">Mean Avg Precision</div>
            </div>
            """, unsafe_allow_html=True)
        with ym_col2:
            map5095_raw = yolo_metrics.get("test_mAP50_95") or yolo_metrics.get("test_map50_95")
            map5095_str = f"{map5095_raw*100:.2f}%" if map5095_raw is not None else "N/A"
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">mAP @ [0.50:0.95]</div>
              <div class="metric-value">{map5095_str}</div>
              <div class="metric-sub">COCO Primary Metric</div>
            </div>
            """, unsafe_allow_html=True)
        with ym_col3:
            prec_raw = yolo_metrics.get("test_precision")
            prec_str = f"{prec_raw*100:.2f}%" if prec_raw is not None else "N/A"
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Precision</div>
              <div class="metric-value">{prec_str}</div>
              <div class="metric-sub">Box Precision</div>
            </div>
            """, unsafe_allow_html=True)
        with ym_col4:
            rec_raw = yolo_metrics.get("test_recall")
            rec_str = f"{rec_raw*100:.2f}%" if rec_raw is not None else "N/A"
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Recall</div>
              <div class="metric-value">{rec_str}</div>
              <div class="metric-sub">Lesion Coverage</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("YOLO test metrics file not found. Values will be displayed once pipeline evaluation has executed.")

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown("#### 📈 Detection Precision-Recall Curves &amp; Training Reports")

    pr_img = find_artifact_file("reports/**/yolo", "BoxPR_curve.png")
    f1_img = find_artifact_file("reports/**/yolo", "BoxF1_curve.png")
    cm_img = find_artifact_file("reports/**/yolo", "confusion_matrix_normalized.png")
    val_sample_img = find_artifact_file("reports/**/yolo", "val_batch0_pred.jpg")

    col_yimg1, col_yimg2 = st.columns(2)
    with col_yimg1:
        if pr_img:
            st.image(str(pr_img), caption="Box Precision-Recall Curve", use_container_width=True)
        else:
            st.info("Precision-Recall curve not available.")
        if cm_img:
            st.image(str(cm_img), caption="Normalized Confusion Matrix (Detections vs Background)", use_container_width=True)

    with col_yimg2:
        if f1_img:
            st.image(str(f1_img), caption="Box F1-Confidence Curve", use_container_width=True)
        else:
            st.info("F1 curve not available.")
        if val_sample_img:
            st.image(str(val_sample_img), caption="Sample Ground-Truth vs Prediction Batch", use_container_width=True)


elif nav_option == "🧠 Scan Classification (Inference)":
    st.markdown("""
    <div class="section-header">
      <h2>Scan Classification Workflow</h2>
      <p>Upload a brain MRI scan for automated pathology classification using InceptionV3 Deep Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-banner">
      <strong>Clinical Protocol:</strong> Upload an axial or coronal brain MRI scan (JPEG, PNG, or BMP format).
      The InceptionV3 model will evaluate the structural features and predict tumor pathology along with a full class probability spectrum.
    </div>
    """, unsafe_allow_html=True)

    col_c_left, col_c_right = st.columns([1, 1], gap="large")

    with col_c_left:
        st.markdown("### 📤 Upload Brain MRI Scan")
        uploaded_classify = st.file_uploader(
            "Select MRI image file:",
            type=["jpg", "jpeg", "png", "bmp"],
            key="classify_uploader",
        )

        if uploaded_classify:
            pil_img = Image.open(uploaded_classify).convert("RGB")
            st.image(pil_img, caption=f"Scan: {uploaded_classify.name}", use_container_width=True)
            w, h = pil_img.size
            st.caption(f"Image Resolution: {w} &times; {h} pixels &bull; RGB channels")

            btn_col1, btn_col2 = st.columns([2, 1])
            with btn_col1:
                run_cls = st.button("🔬 Classify MRI Scan", type="primary", use_container_width=True)
            with btn_col2:
                if st.button("Clear Results", use_container_width=True):
                    if "cls_result" in st.session_state:
                        del st.session_state["cls_result"]
                    st.rerun()

            if run_cls:
                with st.spinner("Analyzing brain scan with InceptionV3 neural network..."):
                    img_bytes = uploaded_classify.getvalue()
                    st.session_state["cls_result"] = call_predict_classification(img_bytes, uploaded_classify.name)
        else:
            st.info("Upload an axial or coronal brain MRI image to begin diagnosis.")

    with col_c_right:
        st.markdown("### 📋 Diagnostic Results")
        cls_result = st.session_state.get("cls_result")

        if cls_result:
            if "error" in cls_result:
                st.error(cls_result["error"])
            else:
                pred_class = cls_result.get("predicted_class", "Unknown")
                conf_val = float(cls_result.get("confidence", 0.0))
                probs = cls_result.get("probabilities", {})
                card_color = CLASS_COLORS.get(pred_class, DEFAULT_COLOR)
                source_run = cls_result.get("verified_source_run_id", "")
                version_str = cls_result.get("verified_model_version", "")

                st.markdown(f"""
                <div class="result-card" style="border-left-color: {card_color};">
                  <div style="color: {card_color}; font-size: 0.82rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px;">
                    Predicted Pathology
                  </div>
                  <div style="color: #f8fafc; font-size: 2.2rem; font-weight: 800; margin: 4px 0;">
                    {pred_class}
                  </div>
                  <div style="color: #94a3b8; font-size: 1.05rem; margin-top: 4px;">
                    Diagnostic Confidence: <strong style="color: #38bdf8;">{conf_val * 100:.2f}%</strong>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                if version_str or source_run:
                    st.caption(f"Verified Model Version: {version_str} &bull; Run ID: {source_run[:12]}...")

                st.markdown("#### Probability Spectrum Across Classes")
                for c_name, p_val in sorted(probs.items(), key=lambda item: -item[1]):
                    bar_color = CLASS_COLORS.get(c_name, DEFAULT_COLOR)
                    pct = p_val * 100.0
                    st.write(f"**{c_name}**: {pct:.2f}%")
                    st.progress(min(max(p_val, 0.0), 1.0))
        else:
            st.markdown("""
            <div class="card-panel" style="text-align: center; padding: 40px 20px;">
              <div style="font-size: 2.5rem; margin-bottom: 10px;">🧠</div>
              <div style="color: #94a3b8; font-size: 1rem;">Awaiting scan upload and classification</div>
              <div style="color: #64748b; font-size: 0.85rem; margin-top: 6px;">Results will appear here upon completion</div>
            </div>
            """, unsafe_allow_html=True)


elif nav_option == "🎯 Tumor Detection & Localization (Inference)":
    st.markdown("""
    <div class="section-header">
      <h2>Tumor Detection &amp; Localization Workflow</h2>
      <p>Spatial lesion localization and bounding box regression using YOLOv8 with real-time confidence thresholding</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-banner">
      <strong>Clinical Protocol:</strong> Adjust the confidence threshold &tau; and upload a brain MRI scan.
      YOLOv8 executes inference using the active threshold to detect lesion boundaries and compute oriented bounding boxes.
    </div>
    """, unsafe_allow_html=True)

    col_th1, col_th2 = st.columns([3, 1])
    with col_th1:
        conf_slider = st.slider(
            "Detection Confidence Threshold (&tau;)",
            min_value=0.05,
            max_value=0.95,
            value=0.70,
            step=0.05,
            key="yolo_conf_slider",
        )
    with col_th2:
        st.markdown(f"""
        <div style="margin-top: 28px;">
          <span class="threshold-badge">Selected &tau; = {conf_slider:.2f}</span>
        </div>
        """, unsafe_allow_html=True)

    col_d_left, col_d_right = st.columns([1, 1], gap="large")

    with col_d_left:
        st.markdown("### 📤 Upload MRI Scan for Localization")
        uploaded_detect = st.file_uploader(
            "Select MRI image file for detection:",
            type=["jpg", "jpeg", "png", "bmp"],
            key="detect_uploader",
        )

        if uploaded_detect:
            pil_det_orig = Image.open(uploaded_detect).convert("RGB")
            st.image(pil_det_orig, caption=f"Original: {uploaded_detect.name}", use_container_width=True)
            w, h = pil_det_orig.size
            st.caption(f"Image Resolution: {w} &times; {h} pixels &bull; RGB channels")

            btn_dcol1, btn_dcol2 = st.columns([2, 1])
            with btn_dcol1:
                run_det = st.button("📍 Detect & Localize Tumors", type="primary", use_container_width=True)
            with btn_dcol2:
                if st.button("Clear Detection Results", use_container_width=True):
                    if "det_result" in st.session_state:
                        del st.session_state["det_result"]
                    st.rerun()

            if run_det:
                with st.spinner(f"Running YOLOv8 tumor localization at threshold &tau;={conf_slider:.2f}..."):
                    det_bytes = uploaded_detect.getvalue()
                    st.session_state["det_result"] = call_predict_detection(
                        det_bytes,
                        uploaded_detect.name,
                        conf_threshold=conf_slider,
                    )
        else:
            st.info("Upload a brain MRI scan on the left to run YOLOv8 tumor detection.")

    with col_d_right:
        st.markdown("### 🎯 Detection &amp; Localization Output")
        det_result = st.session_state.get("det_result")

        if det_result:
            if "error" in det_result:
                st.error(det_result["error"])
            else:
                num_det = int(det_result.get("num_detections", 0))
                conf_applied = float(det_result.get("confidence_threshold_applied", conf_slider))
                annotated_b64 = det_result.get("annotated_image_base64")

                col_det_m1, col_det_m2 = st.columns(2)
                with col_det_m1:
                    st.markdown(f"""
                    <div class="metric-card">
                      <div class="metric-label">Detected Lesions</div>
                      <div class="metric-value">{num_det}</div>
                      <div class="metric-sub">{"Tumor Detected" if num_det == 1 else "Tumors Detected"}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col_det_m2:
                    st.markdown(f"""
                    <div class="metric-card">
                      <div class="metric-label">Threshold Applied</div>
                      <div class="metric-value">&tau; = {conf_applied:.2f}</div>
                      <div class="metric-sub">Server-Side Verified</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br/>", unsafe_allow_html=True)

                if annotated_b64:
                    raw_img_bytes = base64.b64decode(annotated_b64)
                    annotated_pil = Image.open(io.BytesIO(raw_img_bytes))
                    st.image(annotated_pil, caption=f"YOLOv8 Annotated Bounding Boxes (&tau; &ge; {conf_applied:.2f})", use_container_width=True)

                if num_det > 0:
                    st.markdown("#### 📐 Structured Lesion Coordinates")
                    for idx, d in enumerate(det_result.get("detections", []), start=1):
                        cls_name = d.get("class_name", "Unknown")
                        det_conf = float(d.get("confidence", 0.0))
                        bbox = d.get("bbox", {})
                        tag_color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)
                        x1 = bbox.get("x1", 0.0)
                        y1 = bbox.get("y1", 0.0)
                        x2 = bbox.get("x2", 0.0)
                        y2 = bbox.get("y2", 0.0)

                        st.markdown(f"""
                        <div class="detection-item" style="border-left-color: {tag_color};">
                          <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong style="color: {tag_color}; font-size: 1.05rem;">Lesion #{idx}: {cls_name}</strong>
                            <span style="color: #38bdf8; font-weight: 700; font-size: 0.95rem;">Conf: {det_conf*100:.1f}%</span>
                          </div>
                          <div style="color: #94a3b8; font-size: 0.85rem; margin-top: 4px;">
                            Bounding Box: [x1: {x1}, y1: {y1}] &rarr; [x2: {x2}, y2: {y2}]
                          </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.success(f"No tumor lesions detected at the selected confidence threshold (&tau; &ge; {conf_applied:.2f}). If a subtle lesion is suspected, try lowering the confidence threshold slider.")
        else:
            st.markdown("""
            <div class="card-panel" style="text-align: center; padding: 40px 20px;">
              <div style="font-size: 2.5rem; margin-bottom: 10px;">📍</div>
              <div style="color: #94a3b8; font-size: 1rem;">Awaiting scan upload and tumor detection</div>
              <div style="color: #64748b; font-size: 0.85rem; margin-top: 6px;">Bounding box localization results will appear here</div>
            </div>
            """, unsafe_allow_html=True)
