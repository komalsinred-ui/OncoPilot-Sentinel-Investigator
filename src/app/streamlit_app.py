from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="OncoDrift Copilot", layout="wide")
st.title("OncoDrift Copilot — METABRIC")

@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")

mut = load("mutations")
cna = load("cna")
clin_p = load("clinical_patient")
clin_s = load("clinical_sample")

flags = load("variant_flags")

st.subheader("Variant flags preview")
st.write("Rows:", len(flags))
st.dataframe(
    flags[["Sample_ID","Gene","Protein_Change","concordance","drift_flag","late_emergent_flag","suspect_fp_flag","vaf_min","vaf_max","n_timepoints"]]
    .head(50),
    use_container_width=True
)

st.subheader("Dataset sizes")
st.write({
    "mutations": len(mut),
    "cna": len(cna),
    "clinical_patient": len(clin_p),
    "clinical_sample": len(clin_s),
})

st.subheader("Mutation columns")
st.code("\n".join(mut.columns))

st.subheader("Mutation preview")
cols_to_show = [
    c for c in [
        "Hugo_Symbol",
        "Tumor_Sample_Barcode",
        "HGVSp_Short",
        "t_ref_count",
        "t_alt_count",
        "VAF_MEASURED",
        "VAF_BASELINE",
    ] if c in mut.columns
]
st.dataframe(mut[cols_to_show].head(50), use_container_width=True)

