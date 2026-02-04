from pathlib import Path
import json
import pandas as pd
import streamlit as st

from oncodrift.chat.tools import ToolContext, sentinel_alerts, SENTINEL_RULES

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="Data Quality Sentinel", layout="wide")
st.title("🛡️ Data Quality Sentinel")
st.caption("Cohort-wide QC / risk alerts with calibrated severity + explainable scoring.")

@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")

flags = load("variant_flags")
swarm = load("swarm_reports")
liquid = load("liquid_variants_std")
ctx = ToolContext(flags=flags, swarm=swarm, liquid=liquid)

# ---------------------------
# Sidebar controls
# ---------------------------
with st.sidebar:
    st.header("Thresholds")

    min_fp_hotspot = st.number_input(
        "Min suspect FP per gene (hotspot)",
        min_value=1,
        value=3,
        step=1,
    )

    max_drift_low_vaf = st.number_input(
        "Drift low-VAF threshold (vaf_max)",
        min_value=0.0,
        value=0.01,
        step=0.005,
        format="%.4f",
    )

    max_cases_per_rule = st.number_input(
        "Max cases per rule",
        min_value=10,
        value=200,
        step=10,
    )

    st.divider()
    st.header("Display")

    min_level = st.selectbox(
        "Show alerts level ≥",
        ["CRITICAL", "WARNING", "INFO"],
        index=2,  # default INFO (show all)
    )

    show_explanations = st.checkbox("Show severity explanation column", value=False)

run = st.button("🚨 Run Sentinel", type="primary")

if not run:
    st.info("Click **Run Sentinel** to generate cohort-wide alerts.")
    st.stop()

# ---------------------------
# Run Sentinel
# ---------------------------
sent = sentinel_alerts(
    ctx,
    thresholds={
        "min_fp_hotspot": int(min_fp_hotspot),
        "max_drift_low_vaf": float(max_drift_low_vaf),
        "max_cases_per_rule": int(max_cases_per_rule),
    },
)

alerts = sent.get("alerts", [])
st.subheader("Sentinel output")
st.metric("Total alerts", sent.get("n_alerts", 0))

if not alerts:
    st.success("✅ No alerts triggered.")
    st.stop()

# ---------------------------
# Filter by level for display
# ---------------------------
level_rank = {"CRITICAL": 3, "WARNING": 2, "INFO": 1}
cut = level_rank.get(min_level.upper(), 1)

alerts_filtered = [
    a for a in alerts
    if level_rank.get(str(a.get("level", "INFO")).upper(), 1) >= cut
]

st.caption(f"Showing {len(alerts_filtered)} alerts (level ≥ {min_level}).")

# ---------------------------
# Tabs: Summary / Alerts / Rules
# ---------------------------
tab1, tab2, tab3 = st.tabs(["📊 Summary", "📋 Alerts", "📚 Rules"])

with tab1:
    df = pd.DataFrame(alerts_filtered)

    # Rule summary
    if "rule" in df.columns:
        rule_counts = df.groupby(["rule", "level"]).size().reset_index(name="count")
        rule_counts = rule_counts.sort_values(["count"], ascending=False)
        st.subheader("Counts by rule + level")
        st.dataframe(rule_counts, use_container_width=True)

    # Gene summary (when present)
    if "Gene" in df.columns:
        gene_counts = df.groupby(["Gene", "level"]).size().reset_index(name="count")
        gene_counts = gene_counts.sort_values(["count"], ascending=False)
        st.subheader("Counts by gene + level")
        st.dataframe(gene_counts, use_container_width=True)

    # Variant summary (when present)
    if "Variant_Key" in df.columns:
        vk_counts = (
            df.dropna(subset=["Variant_Key"])
              .groupby(["Variant_Key", "level"])
              .size()
              .reset_index(name="count")
              .sort_values("count", ascending=False)
              .head(50)
        )
        st.subheader("Top Variant_Key signals (top 50)")
        st.dataframe(vk_counts, use_container_width=True)

with tab2:
    df = pd.DataFrame(alerts_filtered)

    # Keep table readable
    cols = [c for c in ["rule", "severity", "level", "Sample_ID", "Variant_Key", "Gene", "source", "evidence"] if c in df.columns]
    if show_explanations and "severity_explanation" in df.columns:
        cols.insert(cols.index("severity") + 1, "severity_explanation")

    # If we have columns, show them; otherwise show full df
    if cols:
        df_view = df[cols].copy()
    else:
        df_view = df

    # Sort by severity desc when available
    if "severity" in df_view.columns:
        df_view["severity"] = pd.to_numeric(df_view["severity"], errors="coerce").fillna(0).astype(int)
        df_view = df_view.sort_values("severity", ascending=False)

    st.dataframe(df_view, use_container_width=True, height=520)

    st.download_button(
        "Download alerts (JSON)",
        data=json.dumps(alerts_filtered, indent=2).encode("utf-8"),
        file_name="sentinel_alerts.json",
        mime="application/json",
        key="dl_sentinel_alerts_json",
    )

    st.download_button(
        "Download alerts (CSV)",
        data=df_view.to_csv(index=False).encode("utf-8"),
        file_name="sentinel_alerts.csv",
        mime="text/csv",
        key="dl_sentinel_alerts_csv",
    )

with tab3:
    st.subheader("Rule registry")
    rules = []
    for rid, meta in SENTINEL_RULES.items():
        rules.append({
            "rule_id": rid,
            "description": meta.get("description"),
            "base_severity": meta.get("base_severity"),
            "level_map": meta.get("level_map"),
        })
    st.dataframe(pd.DataFrame(rules), use_container_width=True)

    st.subheader("Active thresholds (this run)")
    st.json(sent.get("thresholds", {}))

