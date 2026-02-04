from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

from oncodrift.chat.tools import ToolContext, investigate

# ---------------------------
# App setup
# ---------------------------
ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

st.info(
    "This page uses a deterministic multi-step investigator agent "
    "that orchestrates cohort tools (no LLM reasoning in selection)."
)

st.set_page_config(
    page_title="Cohort Investigator",
    layout="wide",
)

st.title("🧪 Cohort Investigator")
st.caption(
    "Deterministic, multi-step cohort investigation engine "
    "(no hallucination, fully explainable)."
)

# ---------------------------
# Data loading
# ---------------------------
@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")

flags = load("variant_flags")
swarm = load("swarm_reports")
liquid = load("liquid_variants_std")

ctx = ToolContext(flags=flags, swarm=swarm, liquid=liquid)

# ---------------------------
# Investigator controls
# ---------------------------
with st.sidebar:
    st.header("Investigation settings")

    top_n = st.slider(
        "Number of representative cases",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
    )

    show_raw = st.checkbox("Show raw investigator JSON", value=False)

# ---------------------------
# Query input
# ---------------------------
query = st.text_input(
    "Investigation goal",
    placeholder=(
        "e.g. Find suspicious late-emergent ESR1 cases "
        "and explain why they are concerning"
    ),
)

run_btn = st.button("🔍 Run investigation")

# ---------------------------
# Run investigator
# ---------------------------
if run_btn and query:
    with st.spinner("Running cohort investigation..."):
        result = investigate(ctx, query=query, top_n=top_n)

    if not result.get("found"):
        st.warning(result.get("note", "No results found."))
        st.stop()

    # ---------------------------
    # Summary
    # ---------------------------
    st.subheader("Investigation summary")

    st.markdown(f"**Query:** {result.get('query')}")
    st.markdown(f"**Candidates found:** {result.get('n_candidates')}")

    applied = result.get("applied_filters", {})
    if applied:
        st.markdown("**Applied filters:**")
        st.code(json.dumps(applied, indent=2), language="json")

    # ---------------------------
    # Case table
    # ---------------------------
    cases = pd.DataFrame(result.get("cases", []))
    st.subheader("Representative variants")

    if not cases.empty:
        st.dataframe(cases, use_container_width=True)
    else:
        st.info("No representative cases returned.")
        st.stop()

    # ---------------------------
    # Per-variant deep dives
    # ---------------------------
    st.subheader("Per-variant reviews")

    for i, review in enumerate(result.get("reviews", []), start=1):
        sample_id = review.get("sample_id")
        variant_key = review.get("variant_key")

        with st.expander(f"{i}. {sample_id} — {variant_key}", expanded=False):

            # ---- Flags ----
            st.markdown("### Flags (variant_flags)")
            flags_row = review.get("flags", {})
            if flags_row:
                st.dataframe(
                    pd.DataFrame([flags_row]),
                    use_container_width=True,
                )
            else:
                st.info("No flags row found.")

            # ---- Swarm ----
            st.markdown("### Swarm consensus")
            swarm_block = review.get("swarm", {})
            if isinstance(swarm_block, dict) and swarm_block.get("found") is False:
                st.info(swarm_block.get("note", "No swarm data."))
            else:
                swarm_payload = swarm_block.get("swarm", {})
                if swarm_payload:
                    meta_cols = [
                        "final_label",
                        "concern_score",
                        "confidence_score",
                        "Gene",
                        "Protein_Change",
                        "concordance",
                    ]
                    meta = {
                        k: swarm_payload.get(k)
                        for k in meta_cols
                        if k in swarm_payload
                    }
                    if meta:
                        st.dataframe(
                            pd.DataFrame([meta]),
                            use_container_width=True,
                        )

                    narrative = swarm_payload.get("narrative")
                    if narrative:
                        st.markdown("**Narrative:**")
                        st.write(narrative)

            # ---- Timeline ----
            st.markdown("### Liquid VAF timeline")
            tl = review.get("timeline", {})
            points = tl.get("points", [])

            if points:
                tdf = pd.DataFrame(points)
                tp_order = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
                if "Timepoint" in tdf.columns:
                    tdf["tp_num"] = tdf["Timepoint"].map(tp_order).fillna(999)
                    tdf = tdf.sort_values("tp_num")

                fig = px.line(
                    tdf,
                    x="Timepoint",
                    y="VAF",
                    markers=True,
                    title=f"VAF timeline — {variant_key}",
                )
                st.plotly_chart(fig, use_container_width=True)

                st.download_button(
                    "Download timeline CSV",
                    data=tdf.drop(columns=[c for c in ["tp_num"] if c in tdf.columns])
                            .to_csv(index=False)
                            .encode("utf-8"),
                    file_name=f"timeline_{sample_id}_{variant_key}.csv".replace("/", "_"),
                    mime="text/csv",
                    key=f"dl_timeline_{sample_id}_{variant_key}_{i}".replace("/", "_"),
                )
            else:
                st.info(tl.get("note", "No liquid timeline available."))

    # ---------------------------
    # Raw JSON (optional)
    # ---------------------------
    if show_raw:
        st.subheader("Raw investigator output")
        st.json(result)
