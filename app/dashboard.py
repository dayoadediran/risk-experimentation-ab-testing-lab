"""Interactive Streamlit dashboard for the Risk and Product Experimentation Lab."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

st.set_page_config(page_title="Risk & Product Experimentation Lab", layout="wide")
st.title("Risk and Product Experimentation Lab (13.98M Real A/B Rows + Guardrail Scorecard)")

summary_path = OUT / "summary_metrics.json"
if not summary_path.exists():
    st.warning("Run `python scripts/run_pipeline.py` first to generate outputs.")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))

c1, c2, c3, c4 = st.columns(4)
criteo = summary.get("criteo_14m_real_track", {})
risk = summary.get("payments_risk_ab_simulated", {})
c1.metric("Real A/B Rows Queried", f"{criteo.get('n_total_users', 0):,}")
c2.metric("Max Balanced |SMD|", f"{criteo.get('max_abs_smd_balanced', 0):.5f}")
c3.metric("Simulated Risk A/B Txns", f"{risk.get('n_transactions', 0):,}")
c4.metric("Risk Policy Ship Decision", risk.get("ship_decision", "N/A"))

tab1, tab2, tab3 = st.tabs(["14M Real Criteo CUPED & Peeking", "Real Uplift Targeting", "Payments Risk Guardrail Scorecard"])

with tab1:
    st.image(str(OUT / "charts" / "01_criteo_14m_cuped_and_peeking.png"), use_container_width=True)
    st.subheader("CUPED & ML CUPAC Variance Reduction (Real Criteo)")
    st.dataframe(pd.read_csv(OUT / "tables" / "criteo_03_cuped_variance_reduction.csv"), use_container_width=True)
    st.subheader("Empirical Peeking vs Sequential Testing")
    st.dataframe(pd.read_csv(OUT / "tables" / "criteo_04_peeking_vs_sequential.csv"), use_container_width=True)

with tab2:
    st.image(str(OUT / "charts" / "02_criteo_uplift_targeting_deciles.png"), use_container_width=True)
    st.dataframe(pd.read_csv(OUT / "tables" / "criteo_05_uplift_deciles.csv"), use_container_width=True)

with tab3:
    st.image(str(OUT / "charts" / "03_payments_risk_ab_guardrail_scorecard.png"), use_container_width=True)
    st.subheader("Primary OEC & Non-Inferiority Guardrails (Simulated)")
    st.dataframe(pd.read_csv(OUT / "tables" / "risk_ab_guardrail_scorecard.csv"), use_container_width=True)
    st.subheader("Why Account-Level Randomization Requires Cluster-Robust Delta SEs")
    st.dataframe(pd.read_csv(OUT / "tables" / "risk_ab_cluster_se_audit.csv"), use_container_width=True)
