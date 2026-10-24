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


