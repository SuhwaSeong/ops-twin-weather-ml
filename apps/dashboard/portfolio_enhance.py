# apps/dashboard/portfolio_enhance.py
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from services.ai.model import MODEL_PATH

def _read_metrics():
    mpath = MODEL_PATH.parent / "metrics.json"
    if not mpath.exists():
        return None
    try:
        return json.loads(mpath.read_text(encoding="utf-8"))
    except Exception:
        return None

def render_kpi_cards():
    m = _read_metrics()
    col1, col2, col3 = st.columns(3)
    if not m:
        col1.metric("AUC", "—")
        col2.metric("Accuracy", "—")
        col3.metric("Threshold (min)", "—")
        st.caption("Tip: provide services/ai/metrics.json to show KPIs.")
        return
    auc = m.get("roc_auc", None)
    acc = m.get("accuracy", None)
    thr = m.get("threshold_minutes", None)
    col1.metric("AUC", f"{auc:.3f}" if auc is not None else "—")
    col2.metric("Accuracy", f"{acc:.3f}" if acc is not None else "—")
    col3.metric("Threshold (min)", f"{thr}" if thr is not None else "—")

def render_roc_curve():
    m = _read_metrics()
    if not m:
        st.info("ROC curve: metrics.json not found.")
        return
    fpr = m.get("roc_fpr", None)
    tpr = m.get("roc_tpr", None)
    if not fpr or not tpr:
        st.info("ROC curve: missing roc_fpr/roc_tpr in metrics.json.")
        return
    fpr = np.array(fpr, dtype=float)
    tpr = np.array(tpr, dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Chance", line=dict(dash="dash")))
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    st.plotly_chart(fig, use_container_width=True)

def render_confusion_matrix():
    m = _read_metrics()
    if not m or "confusion_matrix" not in m:
        st.info("Confusion matrix: not available.")
        return
    cm = np.array(m["confusion_matrix"], dtype=int)
    labels = m.get("class_labels", ["On-Time","Delayed"])
    df_cm = pd.DataFrame(cm, index=labels, columns=labels)
    fig = px.imshow(df_cm, text_auto=True, aspect="auto")
    fig.update_layout(xaxis_title="Predicted", yaxis_title="True")
    st.plotly_chart(fig, use_container_width=True)

def render_feature_importance():
    m = _read_metrics()
    fi = None
    if m:
        fi = m.get("feature_importances", None)
    if not fi:
        st.info("Feature importances: not available.")
        return
    df = pd.DataFrame(sorted(fi.items(), key=lambda x: x[1], reverse=True),
                      columns=["feature","importance"])
    fig = px.bar(df, x="importance", y="feature", orientation="h")
    fig.update_layout(xaxis_title="Importance", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
