"""
Real-time cost dashboard for LLM Cost Autopilot.
Run with: streamlit run dashboard/app.py
"""
import sys
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure the project root is on the path when running via `streamlit run dashboard/app.py`
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import MODEL_REGISTRY  # noqa: E402

DB_PATH = Path("autopilot.db")

st.set_page_config(page_title="LLM Cost Autopilot", page_icon="⚡", layout="wide")
st.title("⚡ LLM Cost Autopilot — Cost Dashboard")

if not DB_PATH.exists():
    st.warning("No database found. Start the API and send some requests first.")
    st.stop()


@st.cache_data(ttl=30)
def load_data():
    conn = sqlite3.connect(str(DB_PATH))
    requests_df = pd.read_sql("SELECT * FROM requests", conn, parse_dates=["timestamp"])
    escalations_df = pd.read_sql("SELECT * FROM escalations", conn)
    conn.close()
    return requests_df, escalations_df


requests_df, escalations_df = load_data()

if requests_df.empty:
    st.info("No requests logged yet. Send some requests to the API.")
    st.stop()

# ── Headline metrics ──────────────────────────────────────────────────────────
oracle = MODEL_REGISTRY["gpt-4o"]

requests_df["oracle_cost"] = (
    requests_df["input_tokens"] * oracle.cost_per_input_token
    + requests_df["output_tokens"] * oracle.cost_per_output_token
)

total_actual = requests_df["cost_usd"].sum()
total_oracle = requests_df["oracle_cost"].sum()
savings = total_oracle - total_actual
savings_pct = (savings / total_oracle * 100) if total_oracle > 0 else 0
escalation_rate = requests_df["was_escalated"].mean() * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("💰 Cost Saved", f"${savings:.4f}", f"{savings_pct:.1f}% vs GPT-4o for all")
col2.metric("📊 Actual Spend", f"${total_actual:.4f}")
col3.metric("⬆️ Escalation Rate", f"{escalation_rate:.1f}%")
col4.metric("📨 Total Requests", f"{len(requests_df):,}")

st.divider()

# ── Routing distribution ──────────────────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Model Routing Distribution")
    model_counts = requests_df["routed_model_key"].value_counts().reset_index()
    model_counts.columns = ["Model", "Requests"]
    fig_pie = px.pie(model_counts, values="Requests", names="Model",
                     color_discrete_sequence=px.colors.qualitative.Safe)
    st.plotly_chart(fig_pie, use_container_width=True)

with col_right:
    st.subheader("Tier Distribution")
    tier_counts = requests_df["complexity_tier"].value_counts().sort_index().reset_index()
    tier_counts.columns = ["Tier", "Count"]
    tier_counts["Tier"] = tier_counts["Tier"].map({1: "Tier 1 (Simple)", 2: "Tier 2 (Moderate)", 3: "Tier 3 (Complex)"})
    fig_bar = px.bar(tier_counts, x="Tier", y="Count",
                     color="Tier", color_discrete_sequence=["#2ecc71", "#f39c12", "#e74c3c"])
    st.plotly_chart(fig_bar, use_container_width=True)

# ── Daily cost trend ──────────────────────────────────────────────────────────
st.subheader("Daily Cost: Actual vs GPT-4o Baseline")
requests_df["date"] = requests_df["timestamp"].dt.date
daily = requests_df.groupby("date").agg(
    actual=("cost_usd", "sum"),
    oracle=("oracle_cost", "sum")
).reset_index()

fig_line = go.Figure()
fig_line.add_trace(go.Scatter(x=daily["date"], y=daily["oracle"], name="If we used GPT-4o for everything",
                               line=dict(color="red", dash="dash")))
fig_line.add_trace(go.Scatter(x=daily["date"], y=daily["actual"], name="Actual cost with routing",
                               line=dict(color="green"), fill="tonexty", fillcolor="rgba(46, 204, 113, 0.1)"))
fig_line.update_layout(yaxis_title="Cost (USD)", xaxis_title="Date")
st.plotly_chart(fig_line, use_container_width=True)

# ── Quality score distribution ────────────────────────────────────────────────
verified = requests_df[requests_df["quality_score"].notna()]
if not verified.empty:
    st.subheader("Quality Score Distribution (LLM-as-Judge)")
    fig_hist = px.histogram(verified, x="quality_score", nbins=20, range_x=[0, 1],
                            color_discrete_sequence=["#3498db"])
    st.plotly_chart(fig_hist, use_container_width=True)

# ── Raw request log ───────────────────────────────────────────────────────────
st.subheader("Recent Requests")
display_cols = ["timestamp", "complexity_tier", "routed_model_key", "cost_usd", "latency_ms", "quality_score", "was_escalated"]
st.dataframe(requests_df[display_cols].tail(50).sort_values("timestamp", ascending=False), use_container_width=True)
