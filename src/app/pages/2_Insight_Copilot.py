'''
Docstring for app.pages.2_Insight_Copilot
#Deterministic logic
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")

flags = load("variant_flags")
swarm = load("swarm_reports")
liquid = load("liquid_variants_std")

st.title("Insight Copilot (Chat)")

if "chat" not in st.session_state:
    st.session_state.chat = []

def run_query(prompt: str):
    p = prompt.lower().strip()

    # Default output
    result = {"text": "I can help query the cohort. Try: 'late emergent ESR1', 'top drift', 'suspect fp', 'why review for sample ...'", "df": None}

    # Simple intent rules (V1 deterministic)
    df = flags.merge(swarm[["Sample_ID","Variant_Key","final_label","concern_score","confidence_score","narrative"]], on=["Sample_ID","Variant_Key"], how="left")

    if "late" in p and "emerg" in p:
        out = df[df["late_emergent_flag"] == True].copy()
        if "esr1" in p:
            out = out[out["Gene"].str.upper() == "ESR1"]
        result["text"] = f"Found {len(out)} late-emergent variants." + (" (filtered to ESR1)" if "esr1" in p else "")
        result["df"] = out.sort_values(["final_label","concern_score"], ascending=[True, False]).head(200)

    elif "suspect" in p or "artifact" in p or "false positive" in p:
        out = df[df["suspect_fp_flag"] == True].copy()
        result["text"] = f"Found {len(out)} suspect FP / artifact variants."
        result["df"] = out.sort_values(["concern_score"], ascending=False).head(200)

    elif "drift" in p or "rising" in p:
        out = df[df["drift_flag"] == True].copy()
        result["text"] = f"Found {len(out)} drifting variants (VAF increasing across timepoints)."
        result["df"] = out.sort_values(["concern_score"], ascending=False).head(200)

    elif "review" in p:
        out = df[df["final_label"] == "review"].copy()
        result["text"] = f"Found {len(out)} variants labeled REVIEW by swarm."
        result["df"] = out.sort_values(["concern_score"], ascending=False).head(200)

    elif "why" in p and ("review" in p or "monitor" in p or "artifact" in p):
        # If user includes a sample id or gene, try to narrow
        out = df.copy()
        # naive sample token search
        tokens = prompt.split()
        candidates = [t for t in tokens if "-" in t or t.upper().startswith(("MTS", "MB"))]
        if candidates:
            out = out[out["Sample_ID"].isin(candidates)]
        if "esr1" in p:
            out = out[out["Gene"].str.upper() == "ESR1"]
        out = out.sort_values(["concern_score"], ascending=False).head(5)
        result["text"] = "Top explanations (swarm narrative) for matching variants:"
        result["df"] = out[["Sample_ID","Gene","Protein_Change","final_label","concern_score","confidence_score","narrative"]]

    return result

# Chat UI
user_msg = st.chat_input("Ask me about the cohort (e.g., 'late emergent ESR1', 'top drift', 'suspect fp', 'why review MTS-T0068')")

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("df") is not None:
            st.dataframe(m["df"], use_container_width=True)

if user_msg:
    st.session_state.chat.append({"role": "user", "content": user_msg})

    res = run_query(user_msg)

    st.session_state.chat.append({"role": "assistant", "content": res["text"], "df": res["df"]})

    st.rerun()
    '''


from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

from oncodrift.chat.tools import ToolContext
from oncodrift.chat.openai_agent import run_openai

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="Insight Copilot", layout="wide")
st.title("Insight Copilot (LLM + Tools)")

@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")

flags = load("variant_flags")
swarm = load("swarm_reports")
liquid = load("liquid_variants_std")

ctx = ToolContext(flags=flags, swarm=swarm, liquid=liquid)

show_debug = st.toggle("Show tool calls (debug)", value=False)

# Session chat
if "chat" not in st.session_state:
    st.session_state.chat = []


def _safe_json(obj):
    """Render JSON safely (handles strings/dicts)."""
    if obj is None:
        return None
    if isinstance(obj, (dict, list)):
        return obj
    try:
        return json.loads(obj)
    except Exception:
        return {"raw": str(obj)}


def render_tool_artifacts(tool_log: list, msg_idx: int):
    """
    Render special visualizations/downloads based on tool outputs.
    Keys must be unique across the page, so we include msg_idx + tool_idx.
    """
    if not tool_log:
        return

    for tool_idx, entry in enumerate(tool_log):
        tool_name = entry.get("tool") or entry.get("name")
        tool_output = entry.get("output") or entry.get("result") or {}

        # ---------------------------
        # Drilldown: cases + timelines + applied_filters
        # ---------------------------
        if tool_name == "drilldown_variants":
            applied = tool_output.get("applied_filters", {}) or {}
            note = tool_output.get("note")

            st.subheader("Drilldown summary")

            if applied:
                st.markdown("**Applied filters (deterministic):**")
                st.code(json.dumps(applied, indent=2), language="json")
            else:
                st.info("No applied_filters returned by tool (should not happen).")

            if note:
                st.warning(note)

            cases = pd.DataFrame(tool_output.get("cases", []))
            tdf = pd.DataFrame(tool_output.get("timelines", []))

            st.subheader("Representative cases (drilldown)")
            if not cases.empty:
                st.dataframe(cases, use_container_width=True)
            else:
                st.info("No cases returned.")

            st.subheader("Representative VAF timelines")
            if not tdf.empty:
                tp_order = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
                if "Timepoint" in tdf.columns:
                    tdf["tp_num"] = tdf["Timepoint"].map(tp_order).fillna(999)
                    tdf = tdf.sort_values(["Variant_Key", "tp_num"])

                fig = px.line(
                    tdf,
                    x="Timepoint",
                    y="VAF",
                    color="Variant_Key",
                    markers=True,
                    title="Representative VAF timelines (liquid)",
                )
                st.plotly_chart(fig, use_container_width=True)

                st.download_button(
                    "Download drilldown timelines CSV",
                    data=tdf.drop(columns=[c for c in ["tp_num"] if c in tdf.columns])
                        .to_csv(index=False)
                        .encode("utf-8"),
                    file_name="drilldown_timelines.csv",
                    mime="text/csv",
                    key=f"download_drilldown_{msg_idx}_{tool_idx}",
                )
            else:
                st.info("No timelines returned for these cases (check liquid_variants_std join keys).")

        # ---------------------------
        # Review pack: flags + swarm + votes + timeline
        # ---------------------------
        elif tool_name == "review_variant":
            st.subheader("Variant review pack")

            sample_id = tool_output.get("sample_id")
            variant_key = tool_output.get("variant_key")

            st.markdown(f"**Sample:** `{sample_id}`  \n**Variant:** `{variant_key}`")

            # FLAGS
            flags_row = tool_output.get("flags") or {}
            st.markdown("### Flags (variant_flags)")
            if flags_row:
                st.dataframe(pd.DataFrame([flags_row]), use_container_width=True)
            else:
                st.info("No flags row found for this sample_id + variant_key in variant_flags.")

            # SWARM
            exp = tool_output.get("swarm") or {}
            st.markdown("### Swarm consensus (swarm_reports)")
            if isinstance(exp, dict) and exp.get("found") is False:
                st.info("No swarm report found for this variant.")
            else:
                swarm_block = exp.get("swarm") if isinstance(exp, dict) else None
                if swarm_block:
                    meta_cols = ["final_label", "concern_score", "confidence_score", "Gene", "Protein_Change", "concordance"]
                    meta = {k: swarm_block.get(k) for k in meta_cols if k in swarm_block}
                    if meta:
                        st.dataframe(pd.DataFrame([meta]), use_container_width=True)

                    narrative = swarm_block.get("narrative")
                    if narrative:
                        st.markdown("**Narrative:**")
                        st.write(narrative)

                    votes = _safe_json(swarm_block.get("votes_json"))
                    if votes:
                        with st.expander("Votes (raw)"):
                            st.json(votes)
                else:
                    st.json(_safe_json(exp))

            # TIMELINE
            tl = tool_output.get("timeline") or {}
            points = tl.get("points", []) if isinstance(tl, dict) else []
            st.markdown("### Liquid timeline (liquid_variants_std)")

            if points:
                tdf = pd.DataFrame(points)

                tp_order = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
                if "Timepoint" in tdf.columns:
                    tdf["tp_num"] = tdf["Timepoint"].map(tp_order).fillna(999)
                    tdf = tdf.sort_values("tp_num")

                fig = px.line(tdf, x="Timepoint", y="VAF", markers=True, title="VAF timeline")
                st.plotly_chart(fig, use_container_width=True)

                fname = f"timeline_{sample_id}_{variant_key}.csv".replace("/", "_")
                st.download_button(
                    "Download timeline CSV",
                    data=tdf.drop(columns=[c for c in ["tp_num"] if c in tdf.columns])
                        .to_csv(index=False)
                        .encode("utf-8"),
                    file_name=fname,
                    mime="text/csv",
                    key=f"download_review_timeline_{msg_idx}_{tool_idx}",
                )
            else:
                st.info("No timeline points returned (variant may not exist in liquid_variants_std).")

        # ---------------------------
        # RAG: retrieved KB chunks
        # ---------------------------
        elif tool_name == "retrieve_knowledge":
            st.subheader("Knowledge base (RAG) — retrieved evidence")

            note = tool_output.get("note")
            if note:
                st.info(note)

            chunks = tool_output.get("chunks", []) or []
            if not chunks:
                st.warning("No KB chunks retrieved.")
            else:
                for c in chunks:
                    chunk_id = c.get("chunk_id", "")
                    source_path = c.get("source_path", "")
                    score = c.get("score", None)
                    text = c.get("text", "")

                    header = f"**{chunk_id}**"
                    if score is not None:
                        try:
                            header += f"  \nscore: `{float(score):.3f}`"
                        except Exception:
                            header += f"  \nscore: `{score}`"
                    if source_path:
                        header += f"  \nsource: `{source_path}`"

                    st.markdown(header)
                    st.write(text)
                    st.divider()

                st.download_button(
                    "Download retrieved KB chunks (JSON)",
                    data=json.dumps(chunks, indent=2).encode("utf-8"),
                    file_name="retrieved_kb_chunks.json",
                    mime="application/json",
                    key=f"download_kb_{msg_idx}_{tool_idx}",
                )


# Render history
for msg_idx, m in enumerate(st.session_state.chat):
    with st.chat_message(m["role"]):
        st.write(m["content"])

        if show_debug and m.get("tool_log") is not None:
            with st.expander("Tool calls"):
                st.json(m["tool_log"])

        if m.get("tool_log"):
            render_tool_artifacts(m["tool_log"], msg_idx=msg_idx)


# New user message
user_msg = st.chat_input(
    "Ask: 'show 5 representative late emergent ESR1 cases and plot timelines', "
    "'review variant sample MTS-T0068 variant p.D538G', "
    "'top 5 drifting variants in PIK3CA', etc."
)

if user_msg:
    st.session_state.chat.append({"role": "user", "content": user_msg})

    res = run_openai(ctx, user_msg, model="gpt-4.1-mini")

    if "error" in res:
        assistant_text = res["error"]
        tool_log = []
    else:
        assistant_text = res.get("answer", "")
        tool_log = res.get("tool_log", [])

    st.session_state.chat.append(
        {"role": "assistant", "content": assistant_text, "tool_log": tool_log}
    )

    st.rerun()



    
