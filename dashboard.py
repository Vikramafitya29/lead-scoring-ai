"""Streamlit dashboard for lead-scoring insights."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="Lead Scoring Dashboard", layout="wide")
st.title("Healthcare Inbound Lead Scoring")

metadata_path = Path("model_metadata.joblib")
scored_path = Path("scored_leads_export.csv")

if not metadata_path.exists():
    st.warning("Run train_model.py to generate model_metadata.joblib")
    st.stop()

metadata = joblib.load(metadata_path)

col1, col2, col3 = st.columns(3)
col1.metric("Model AUC", metadata.get("auc", "NA"))
col2.metric("Train Rows", metadata.get("train_rows", "NA"))
col3.metric("Test Rows", metadata.get("test_rows", "NA"))

st.subheader("Bias Detection (by Source)")
st.json(metadata.get("bias", {}))

if scored_path.exists():
    scored = pd.read_csv(scored_path)

    st.subheader("Lead Score Distribution")
    fig_dist = px.histogram(scored, x="score", nbins=20, title="Lead Score Distribution")
    st.plotly_chart(fig_dist, use_container_width=True)

    st.subheader("Conversion Prediction")
    fig_prob = px.scatter(
        scored,
        x="score",
        y="probability",
        color="priority",
        title="Score vs Predicted Show Probability",
    )
    st.plotly_chart(fig_prob, use_container_width=True)

    st.subheader("Agent Performance")
    if {"agent_name", "show_status"}.issubset(scored.columns):
        perf = scored.groupby("agent_name", as_index=False)["show_status"].mean()
        perf["show_rate"] = (perf["show_status"] * 100).round(2)
        fig_agent = px.bar(perf, x="agent_name", y="show_rate", title="Agent Show Rate (%)")
        st.plotly_chart(fig_agent, use_container_width=True)
    else:
        st.info("Add columns: agent_name, show_status in scored_leads_export.csv to enable agent performance view")
else:
    st.info("Place scored_leads_export.csv in project root to render live dashboards")

with st.expander("Classification report"):
    st.code(json.dumps(metadata.get("classification_report", {}), indent=2))
