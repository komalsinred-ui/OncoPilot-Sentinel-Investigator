from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
import json 
ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")

st.title("Cohort Query")

flags = load("variant_flags")
liquid = load("liquid_variants_std")
swarm = load("swarm_reports")

# Filters
genes = sorted(flags["Gene"].dropna().unique().tolist())
gene_pick = st.multiselect("Gene(s)", genes, default=["ESR1", "PIK3CA", "TP53"] if "ESR1" in genes else genes[:3])

concord_pick = st.multiselect("Concordance", ["shared", "tissue_only", "liquid_only"], default=["shared", "liquid_only"])
drift_only = st.checkbox("Show drift only", value=False)
late_only = st.checkbox("Show late-emergent only", value=False)
suspect_only = st.checkbox("Show suspect FP only", value=False)

filtered = flags[flags["Gene"].isin(gene_pick) & flags["concordance"].isin(concord_pick)].copy()
if drift_only:
    filtered = filtered[filtered["drift_flag"] == True]
if late_only:
    filtered = filtered[filtered["late_emergent_flag"] == True]
if suspect_only:
    filtered = filtered[filtered["suspect_fp_flag"] == True]

st.subheader("Filtered variants")
st.write("Rows:", len(filtered))
st.dataframe(
    filtered[["Sample_ID","Gene","Protein_Change","concordance","drift_flag","late_emergent_flag","suspect_fp_flag","vaf_min","vaf_max","n_timepoints"]]
    .head(200),
    use_container_width=True
)

# Pick a sample+variant to plot timeline
st.subheader("VAF timeline (liquid)")
if len(filtered) > 0:
    sample = st.selectbox("Sample", sorted(filtered["Sample_ID"].unique().tolist()))
    var_options = filtered[filtered["Sample_ID"] == sample]["Variant_Key"].unique().tolist()
    variant_key = st.selectbox("Variant", var_options)

    sr0 = None
    sr = swarm[(swarm["Sample_ID"] == sample) & (swarm["Variant_Key"] == variant_key)]

    if len(sr) > 0:
        sr0 = sr.iloc[0]
        #older code
        '''st.metric("Decision", sr0["final_label"])
        st.metric("Concern score", f'{sr0["concern_score"]:.1f}/100')
        st.metric("Confidence score", f'{sr0["confidence_score"]:.1f}/100')'''

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Decision**")
            st.markdown(f"### {sr0['final_label'].upper()}")

        with c2:
            st.markdown("**Concern**")
            st.markdown(f"### {sr0['concern_score']:.1f}")

        with c3:
            st.markdown("**Confidence**")
            st.markdown(f"### {sr0['confidence_score']:.1f}")

        st.write(sr0["narrative"])

        if sr0 is not None and "votes_json" in sr0:
            with st.expander("Swarm votes (audit trace)"):
                st.json(json.loads(sr0["votes_json"]))
    else:
        st.warning("No swarm report found for this sample/variant.")

           

    ts = liquid[(liquid["Sample_ID"] == sample) & (liquid["Variant_Key"] == variant_key)].copy()
    tp_order = {"T1": 1, "T2": 2, "T3": 3}
    ts["tp_num"] = ts["Timepoint"].map(tp_order)
    ts = ts.sort_values("tp_num")

    if ts["Timepoint"].nunique() == 1:
        fig = px.scatter(ts, x="Timepoint", y="VAF", title=f"{sample} — {variant_key} (single timepoint)")
    else:
        fig = px.line(ts, x="Timepoint", y="VAF", markers=True, title=f"{sample} — {variant_key}")

    st.plotly_chart(fig, use_container_width=True)
  

    # Download
    import json
    
    report = {
    "sample_id": sample,
    "variant_key": variant_key,
    "swarm": sr0.to_dict() if sr0 is not None else None,
    "timeline": ts[["Timepoint", "VAF"]].to_dict(orient="records"),
    }
    labels = ["monitor", "review", "likely_artifact"]
    label_pick = st.multiselect("Swarm decision", labels, default=["review", "likely_artifact"])
    filtered = filtered.merge(swarm[["Sample_ID","Variant_Key","final_label"]], on=["Sample_ID","Variant_Key"], how="left")
    filtered = filtered[filtered["final_label"].isin(label_pick)]

    st.download_button(
    "Download JSON report",
    data=json.dumps(report, indent=2).encode("utf-8"),
    file_name=f"{sample}_{variant_key.replace('|','_')}_report.json",
    mime="application/json",
    )

    st.download_button(
    "Download timeline CSV",
    data=ts[["Timepoint", "VAF"]].to_csv(index=False).encode("utf-8"),
    file_name=f"{sample}_{variant_key.replace('|','_')}_timeline.csv",
    mime="text/csv",
    )

    st.download_button(
        "Download filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="oncodrift_filtered_variants.csv",
        mime="text/csv",
    )
else:
    st.info("No rows match your filters.")
