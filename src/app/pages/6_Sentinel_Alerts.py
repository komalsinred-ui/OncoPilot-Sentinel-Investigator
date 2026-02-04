from pathlib import Path
import json
import pandas as pd
import streamlit as st

# ---------------------------
# App setup
# ---------------------------
ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(
    page_title="Sentinel Alerts",
    layout="wide",
)

st.title("🚨 Sentinel Alerts & Thresholds")
st.caption(
    "Automated, deterministic alerts generated from Data Quality Sentinel signals."
)

# ---------------------------
# Load data
# ---------------------------
@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")

flags = load("variant_flags")
swarm = load("swarm_reports")

# ---------------------------
# Threshold configuration
# ---------------------------
THRESHOLDS = {
    "late_emergent_single_tp": {
        "level": "CRITICAL",
        "description": "Late-emergent variant detected with <2 timepoints"
    },
    "drift_low_vaf": {
        "level": "WARNING",
        "description": "Drift flagged but max VAF < 1%"
    },
    "suspect_fp_hotspot": {
        "level": "WARNING",
        "description": "High concentration of suspect FP in a gene"
    },
    "no_swarm_support": {
        "level": "INFO",
        "description": "Variant lacks swarm consensus"
    },
}

# ---------------------------
# Alert generation
# ---------------------------
alerts = []

# 1️⃣ Late-emergent but weak longitudinal support
if {"late_emergent_flag", "n_timepoints"}.issubset(flags.columns):
    le = flags[(flags["late_emergent_flag"] == True) & (flags["n_timepoints"] < 2)]

    for _, r in le.iterrows():
        alerts.append({
            "level": "CRITICAL",
            "rule": "late_emergent_single_tp",
            "Sample_ID": r["Sample_ID"],
            "Variant_Key": r["Variant_Key"],
            "Gene": r.get("Gene"),
            "details": "Late-emergent flagged with only one timepoint",
        })

# 2️⃣ Drift but very low VAF
if {"drift_flag", "vaf_max"}.issubset(flags.columns):
    drift = flags[(flags["drift_flag"] == True) & (flags["vaf_max"] < 0.01)]

    for _, r in drift.iterrows():
        alerts.append({
            "level": "WARNING",
            "rule": "drift_low_vaf",
            "Sample_ID": r["Sample_ID"],
            "Variant_Key": r["Variant_Key"],
            "Gene": r.get("Gene"),
            "details": f"Drift flagged but vaf_max={r.get('vaf_max')}",
        })

# 3️⃣ Suspect FP clustering by gene
if "suspect_fp_flag" in flags.columns:
    fp = flags[flags["suspect_fp_flag"] == True]
    fp_counts = fp.groupby("Gene").size()

    for gene, cnt in fp_counts.items():
        if cnt >= 3:
            alerts.append({
                "level": "WARNING",
                "rule": "suspect_fp_hotspot",
                "Gene": gene,
                "count": int(cnt),
                "details": f"{cnt} suspect FP variants detected",
            })

# 4️⃣ No swarm support
if not swarm.empty:
    merged = flags.merge(
        swarm[["Sample_ID", "Variant_Key"]],
        on=["Sample_ID", "Variant_Key"],
        how="left",
        indicator=True,
    )

    no_swarm = merged[merged["_merge"] == "left_only"]

    for _, r in no_swarm.iterrows():
        alerts.append({
            "level": "INFO",
            "rule": "no_swarm_support",
            "Sample_ID": r["Sample_ID"],
            "Variant_Key": r["Variant_Key"],
            "Gene": r.get("Gene"),
            "details": "Variant has no swarm consensus",
        })

# ---------------------------
# Display alerts
# ---------------------------
alerts_df = pd.DataFrame(alerts)

st.subheader("Alert summary")

if alerts_df.empty:
    st.success("✅ No sentinel alerts triggered.")
    st.stop()

severity_order = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
alerts_df["severity_rank"] = alerts_df["level"].map(severity_order)
alerts_df = alerts_df.sort_values("severity_rank")

st.metric("Total alerts", len(alerts_df))
st.metric("Critical alerts", int((alerts_df["level"] == "CRITICAL").sum()))

# ---------------------------
# Alert table
# ---------------------------
st.subheader("Triggered alerts")
st.dataframe(
    alerts_df.drop(columns=["severity_rank"]),
    use_container_width=True,
)

# ---------------------------
# Export
# ---------------------------
st.download_button(
    "Download alerts (JSON)",
    data=json.dumps(alerts, indent=2).encode("utf-8"),
    file_name="sentinel_alerts.json",
    mime="application/json",
)
