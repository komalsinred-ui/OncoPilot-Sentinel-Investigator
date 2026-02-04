from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

from oncodrift.chat.tools import ToolContext, sentinel_alerts, investigate_alerts


def _json_safe(obj):
    try:
        return json.loads(json.dumps(obj, default=str))
    except Exception:
        return str(obj)


def _as_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="Handshake", layout="wide")
st.title("🔗 Investigator–Sentinel Handshake")
st.caption("Sentinel alerts → auto-investigation packs (deterministic, explainable).")

# ============================
# Quick navigation (anchors)
# ============================
st.markdown("### Quick navigation")
c1, c2, c3, c4, c5 = st.columns(5)

st.markdown('<div id="sentinel"></div>', unsafe_allow_html=True)
if c1.button("Sentinel"):
    st.session_state["_jump"] = "sentinel"

st.markdown('<div id="alerts_summary"></div>', unsafe_allow_html=True)
if c2.button("Alerts summary"):
    st.session_state["_jump"] = "alerts_summary"

st.markdown('<div id="handshake"></div>', unsafe_allow_html=True)
if c3.button("Handshake"):
    st.session_state["_jump"] = "handshake"

st.markdown('<div id="investigation_summary"></div>', unsafe_allow_html=True)
if c4.button("Investigation summary"):
    st.session_state["_jump"] = "investigation_summary"

st.markdown('<div id="final_report"></div>', unsafe_allow_html=True)
if c5.button("Final report"):
    st.session_state["_jump"] = "final_report"

jump = st.session_state.get("_jump")
if jump:
    st.markdown(f"<script>window.location.hash='{jump}';</script>", unsafe_allow_html=True)
    st.session_state["_jump"] = None
st.divider()


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


flags = load("variant_flags")
swarm = load("swarm_reports")
liquid = load("liquid_variants_std")
ctx = ToolContext(flags=flags, swarm=swarm, liquid=liquid)

# ============================
# Sidebar (CLEANED)
# ============================
with st.sidebar:
    st.header("Settings")

    clean_mode = st.checkbox("Clean mode (demo)", value=True)
    show_debug = st.checkbox("Show debug panels", value=False)

    min_level = st.selectbox("Investigate severity ≥", ["CRITICAL", "WARNING", "INFO"], index=0)
    max_investigations = st.slider("Max investigations", 1, 30, 10, 1)

    show_details = st.checkbox("Show investigation details", value=not clean_mode)
    expand_details = st.checkbox("Expand all detail panels", value=False)

    st.subheader("Thresholds")
    min_fp_hotspot = st.number_input("Min suspect FP per gene (hotspot)", min_value=1, value=3, step=1)
    max_drift_low_vaf = st.number_input(
        "Drift low-VAF threshold (vaf_max)", min_value=0.0, value=0.01, step=0.005, format="%.4f"
    )
    max_cases_per_rule = st.number_input("Max cases per rule", min_value=10, value=200, step=10)

    st.subheader("Display / Handshake")
    use_aggregated = st.checkbox("Use aggregated alerts (recommended)", value=True)
    samples_per_group = st.slider("Samples per group to investigate", 1, 10, 3, 1)

    st.subheader("Selection strategy")
    strategy_label = st.selectbox(
        "Selection strategy",
        ["Balanced across rules (recommended)", "Top severity (classic)"],
        index=0,
    )
    st.caption("Balanced = avoids one rule dominating the run.")

    max_per_rule = st.number_input("Max variants per rule", min_value=1, value=3, step=1)
    max_per_gene = st.number_input("Max variants per gene", min_value=1, value=3, step=1)

run = st.button("🚨 Run Sentinel → Investigator")

if not run:
    st.info("Click **Run Sentinel → Investigator** to generate alerts and auto-investigate.")
    st.stop()

# ============================
# 1) Run Sentinel
# ============================
sent = sentinel_alerts(
    ctx,
    thresholds={
        "min_fp_hotspot": int(min_fp_hotspot),
        "max_drift_low_vaf": float(max_drift_low_vaf),
        "max_cases_per_rule": int(max_cases_per_rule),
        "group_mode": "rule_gene",
        "max_samples_per_group": 25,
    },
)

alerts_raw = sent.get("alerts_raw", [])
alerts_agg = sent.get("alerts_agg", [])

if use_aggregated and len(alerts_agg) > 0:
    alerts = alerts_agg
    showing = "groups"
else:
    alerts = alerts_raw
    showing = "raw alerts"
    if use_aggregated:
        st.warning("No aggregated groups were formed. Falling back to raw alerts.")

# ============================
# 2) Handshake config (computed early)
# ============================
level_to_min_sev = {"CRITICAL": 80, "WARNING": 40, "INFO": 0}
min_severity = level_to_min_sev.get(min_level.upper(), 80)
strategy_code = "balanced_rules" if str(strategy_label).startswith("Balanced") else "top_severity"

# Run status banner
st.success(
    f"Run complete — Showing {showing}. "
    f"Min={min_level} (sev≥{min_severity}), Strategy={strategy_code}, "
    f"Max investigations={max_investigations}"
)

# ============================
# Sentinel UI
# ============================
st.subheader("Sentinel output")
c1, c2, c3 = st.columns(3)
c1.metric("Total raw alerts", int(sent.get("n_alerts", len(alerts_raw))))
c2.metric("Total groups", int(sent.get("n_groups", len(alerts_agg))))
c3.metric("Showing", "Groups" if showing == "groups" else "Raw alerts")
st.caption(f"Raw alerts: {len(alerts_raw)} | Aggregated groups: {len(alerts_agg)}")

if not alerts:
    st.info("No alerts selected for investigation with current filters.")
    st.stop()

# ----------------------------
# Normalized Sentinel display table (raw + groups)
# ----------------------------
rows_disp = []

if showing == "groups":
    for a in alerts:
        top = a.get("top_alert") if isinstance(a.get("top_alert"), dict) else {}
        ev = top.get("evidence") if isinstance(top.get("evidence"), dict) else {}

        sv = a.get("sample_variants") if isinstance(a.get("sample_variants"), list) else []
        sv_count = len(sv)

        preview_n = min(3, sv_count)
        sv_preview = []
        for s in sv[:preview_n]:
            sid = (s or {}).get("Sample_ID")
            vk = (s or {}).get("Variant_Key")
            if sid and vk:
                sv_preview.append(f"{sid} | {vk}")
        sv_preview = "; ".join(sv_preview)

        rows_disp.append({
            "view": "group",
            "group_key": a.get("group_key") or a.get("id") or a.get("group"),
            "rule": top.get("rule") or a.get("rule"),
            "level": top.get("level") or a.get("level"),
            "severity": _as_int(top.get("severity") or a.get("severity"), 0),

            "Gene": top.get("Gene") or ev.get("Gene") or a.get("Gene"),

            "late_emergent_flag": bool(ev.get("late_emergent_flag")) if ev else False,
            "drift_flag": bool(ev.get("drift_flag")) if ev else False,
            "suspect_fp_flag": bool(ev.get("suspect_fp_flag")) if ev else False,

            "sample_variants_count": sv_count,
            "sample_variants_preview": sv_preview,

            "top_alert_preview": (
                f"{top.get('rule','')} | {top.get('level','')} | "
                f"sev={top.get('severity','')} | {top.get('Gene','') or ev.get('Gene','')} | "
                f"{top.get('Sample_ID','')} | {top.get('Variant_Key','')}"
            ).strip(" |"),
        })

else:
    for a in alerts:
        ev = a.get("evidence") if isinstance(a.get("evidence"), dict) else {}
        rows_disp.append({
            "view": "raw",
            "group_key": "",
            "rule": a.get("rule"),
            "level": a.get("level"),
            "severity": _as_int(a.get("severity"), 0),

            "Gene": a.get("Gene") or ev.get("Gene"),

            "late_emergent_flag": bool(ev.get("late_emergent_flag")) if ev else False,
            "drift_flag": bool(ev.get("drift_flag")) if ev else False,
            "suspect_fp_flag": bool(ev.get("suspect_fp_flag")) if ev else False,

            "Sample_ID": a.get("Sample_ID"),
            "Variant_Key": a.get("Variant_Key"),
        })

df_show = pd.DataFrame(rows_disp)

base_cols = [
    "view", "group_key", "rule", "level", "severity", "Gene",
    "late_emergent_flag", "drift_flag", "suspect_fp_flag",
]
group_cols = ["sample_variants_count", "sample_variants_preview", "top_alert_preview"]
raw_cols = ["Sample_ID", "Variant_Key"]

cols = [c for c in base_cols if c in df_show.columns]
cols += [c for c in (group_cols if showing == "groups" else raw_cols) if c in df_show.columns]
df_show = df_show[cols]

with st.expander("Sentinel alert table", expanded=not clean_mode):
    st.dataframe(df_show, use_container_width=True)

st.download_button(
    "Download alerts (JSON)",
    data=json.dumps(alerts, indent=2).encode("utf-8"),
    file_name="sentinel_alerts.json",
    mime="application/json",
    key="dl_alerts_json",
)

# ============================
# Alerts summary + Limitations (COLLAPSIBLE)
# Uses NORMALIZED df_show
# ============================
with st.expander("🧾 Alerts summary + Limitations", expanded=not clean_mode):
    st.markdown("### 🧾 Alerts summary")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Raw alerts", int(sent.get("n_alerts", len(alerts_raw))))
    k2.metric("Aggregated groups", int(sent.get("n_groups", len(alerts_agg))))
    k3.metric("Showing", "Groups" if showing == "groups" else "Raw alerts")
    k4.metric("Alerts used for handshake", int(len(alerts)))

    left, right = st.columns(2)

    with left:
        st.markdown("#### Top rules (current view)")
        if not df_show.empty and "rule" in df_show.columns:
            top_rules = (
                df_show.dropna(subset=["rule"])
                .groupby("rule")
                .size()
                .reset_index(name="count")
                .sort_values("count", ascending=False)
                .head(15)
            )
            st.dataframe(top_rules, use_container_width=True, hide_index=True)
        else:
            st.info("No rule breakdown available.")

    with right:
        st.markdown("#### Top genes (current view)")
        if not df_show.empty and "Gene" in df_show.columns:
            top_genes = (
                df_show.dropna(subset=["Gene"])
                .groupby("Gene")
                .size()
                .reset_index(name="count")
                .sort_values("count", ascending=False)
                .head(15)
            )
            st.dataframe(top_genes, use_container_width=True, hide_index=True)
        else:
            st.info("No gene breakdown available.")

    st.markdown("#### Flag highlights (current view)")
    if not df_show.empty:
        f1, f2, f3 = st.columns(3)
        if "late_emergent_flag" in df_show.columns:
            f1.metric("Late-emergent flagged", int(df_show["late_emergent_flag"].sum()))
        if "drift_flag" in df_show.columns:
            f2.metric("Drift flagged", int(df_show["drift_flag"].sum()))
        if "suspect_fp_flag" in df_show.columns:
            f3.metric("Suspect FP flagged", int(df_show["suspect_fp_flag"].sum()))

    st.markdown("### ⚠️ Limitations / Guardrails")
    limitations_ui = [
        "Not a clinical decision-maker: outputs are triage signals to prioritize review.",
        "Deterministic logic only (no LLM-generated recommendations in this page).",
        "Coverage gaps: missing swarm/timeline data may reflect missing inputs, not variant invalidity.",
        "Low VAF is noise-sensitive; thresholds should be validated per assay/site.",
        "Grouping by rule+gene can hide variant-level heterogeneity—inspect sample_variants for specifics.",
        "Designed for de-identified / research workflows; validate governance before clinical use.",
    ]
    st.info("\n".join([f"- {x}" for x in limitations_ui]))

# ============================
# Handshake call
# ============================
st.subheader("Handshake investigation packs")

handshake = investigate_alerts(
    ctx,
    alerts=alerts,
    min_severity=int(min_severity),
    max_investigations=int(max_investigations),
    samples_per_group=int(samples_per_group),
    strategy=strategy_code,
    max_per_gene=int(max_per_gene),
    max_per_rule=int(max_per_rule),
)

if not clean_mode:
    st.caption(f"Strategy used: {handshake.get('strategy')}")

if show_debug and (not clean_mode):
    with st.expander("Selection stats (debug)", expanded=False):
        st.json(handshake.get("selection_stats", {}))

c1, c2, c3 = st.columns(3)
c1.metric("Min severity", int(min_severity))
c2.metric("Selected variants", int(handshake.get("n_selected_variants", 0)))
c3.metric("Investigated variants", int(handshake.get("n_investigated", 0)))

unresolved = handshake.get("unresolved_alerts", [])
if unresolved:
    with st.expander("Unresolved alerts (not variant-specific)", expanded=False):
        st.json(unresolved)

packs = handshake.get("investigations", [])
if not packs:
    st.warning("No variant-level alerts matched your severity filter.")
    st.stop()

# ============================
# Investigation Summary
# ============================
st.markdown("## 📌 Investigation summary")

def _safe_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default

def _safe_float(x):
    try:
        return float(x)
    except Exception:
        return None

rows = []
for pack in packs:
    picked_from = pack.get("picked_from") or {}
    review = pack.get("review", {}) or {}

    sample_id = pack.get("sample_id")
    variant_key = pack.get("variant_key")

    rule = picked_from.get("rule")
    level = picked_from.get("level")
    sev = picked_from.get("severity")

    flags_row = (review.get("flags") or {})
    gene = flags_row.get("Gene") or picked_from.get("Gene")

    swarm_block = (review.get("swarm") or {})
    swarm_found = not (isinstance(swarm_block, dict) and swarm_block.get("found") is False)

    swarm_payload = (swarm_block.get("swarm") if isinstance(swarm_block, dict) else {}) or {}
    final_label = swarm_payload.get("final_label")
    concern_score = _safe_float(swarm_payload.get("concern_score"))
    confidence_score = _safe_float(swarm_payload.get("confidence_score"))

    tl = (review.get("timeline") or {})
    points = (tl.get("points") or [])
    has_timeline = len(points) > 0

    vaf_peak = None
    n_tp = 0
    if has_timeline:
        vafs = []
        tps = set()
        for p in points:
            if p.get("Timepoint") is not None:
                tps.add(p.get("Timepoint"))
            vv = _safe_float(p.get("VAF"))
            if vv is not None:
                vafs.append(vv)
        n_tp = len(tps)
        vaf_peak = max(vafs) if vafs else None

    rows.append({
        "rule": rule,
        "level": level,
        "severity": _safe_int(sev, 0),
        "Gene": gene,
        "Sample_ID": sample_id,
        "Variant_Key": variant_key,
        "swarm_found": bool(swarm_found),
        "final_label": final_label,
        "concern_score": concern_score,
        "confidence_score": confidence_score,
        "has_timeline": bool(has_timeline),
        "n_timepoints": int(n_tp),
        "vaf_peak": vaf_peak,
    })

summary_df = pd.DataFrame(rows)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Investigations", len(summary_df))
k2.metric("With swarm coverage", int(summary_df["swarm_found"].sum()) if "swarm_found" in summary_df else 0)
k3.metric("With timelines", int(summary_df["has_timeline"].sum()) if "has_timeline" in summary_df else 0)
k4.metric("Unique genes", summary_df["Gene"].nunique(dropna=True) if "Gene" in summary_df else 0)

left, right = st.columns(2)
with left:
    st.markdown("### Top rules")
    if "rule" in summary_df and len(summary_df):
        top_rules = summary_df.groupby("rule").size().reset_index(name="count").sort_values("count", ascending=False)
        st.dataframe(top_rules, use_container_width=True, hide_index=True)

with right:
    st.markdown("### Top genes")
    if "Gene" in summary_df and len(summary_df):
        top_genes = (
            summary_df.dropna(subset=["Gene"])
            .groupby("Gene")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
            .head(25)
        )
        st.dataframe(top_genes, use_container_width=True, hide_index=True)

st.markdown("### Investigation table (flattened)")
st.dataframe(summary_df.sort_values(["severity", "rule"], ascending=[False, True]), use_container_width=True)

st.download_button(
    "Download investigation summary (CSV)",
    data=summary_df.to_csv(index=False).encode("utf-8"),
    file_name="handshake_investigation_summary.csv",
    mime="text/csv",
    key="dl_summary_csv",
)

st.download_button(
    "Download investigation summary (JSON)",
    data=json.dumps(rows, indent=2).encode("utf-8"),
    file_name="handshake_investigation_summary.json",
    mime="application/json",
    key="dl_summary_json",
)

if (not clean_mode) and ("severity" in summary_df.columns) and len(summary_df):
    st.markdown("### Severity distribution")
    fig_hist = px.histogram(summary_df, x="severity")
    st.plotly_chart(fig_hist, use_container_width=True)

st.divider()

# ============================
# Final run report (exportable)
# ============================
st.markdown("## 📦 Final run report (exportable)")

alerts_summary = {
    "total_raw_alerts": sent.get("n_alerts", len(alerts_raw)),
    "total_groups": sent.get("n_groups", len(alerts_agg)),
    "showing": showing,
    "top_rules_selected": (handshake.get("selection_stats", {}) or {}).get("rule_counts", {}),
    "top_genes_selected": (handshake.get("selection_stats", {}) or {}).get("gene_counts", {}),
}

limitations_report = [
    "This system does not make clinical treatment decisions.",
    "All recommendations are deterministic and require human review.",
    "Absence of swarm support may reflect coverage gaps, not variant invalidity.",
    "Low VAF signals may be influenced by assay noise.",
    "The system does not infer causality or treatment response.",
]

final_report = {
    "run_metadata": {
        "min_level": min_level,
        "min_severity": int(min_severity),
        "strategy": handshake.get("strategy"),
        "showing": showing,
        "use_aggregated": bool(use_aggregated),
        "samples_per_group": int(samples_per_group),
        "max_investigations": int(max_investigations),
        "thresholds": sent.get("thresholds", {}),
        "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
    },
    "kpis": {
        "n_raw_alerts": int(sent.get("n_alerts", 0)),
        "n_groups": int(sent.get("n_groups", 0)),
        "n_input_alerts_used": int(len(alerts)),
        "n_selected_variants": int(handshake.get("n_selected_variants", 0)),
        "n_investigated": int(handshake.get("n_investigated", 0)),
    },
    "selection_stats": handshake.get("selection_stats", {}),
    "alerts_summary": alerts_summary,
    "investigations": packs,
    "limitations": limitations_report,
    "sources": handshake.get("sources", []),
}

if show_debug and (not clean_mode):
    with st.expander("Preview final report (JSON)", expanded=False):
        st.json(final_report)

st.download_button(
    "Download final run report (JSON)",
    data=json.dumps(_json_safe(final_report), indent=2).encode("utf-8"),
    file_name="oncopilot_final_run_report.json",
    mime="application/json",
    key="dl_final_report_json",
)

# ============================
# Investigation pack details (TOGGLE)
# ============================
if show_details:
    st.subheader("Investigation packs (details)")

    for i, pack in enumerate(packs, start=1):
        picked_from = pack.get("picked_from") or {}
        review = pack.get("review") or {}
        rec = pack.get("recommendation") or {}

        trigger_alert = (picked_from.get("top_alert") or picked_from) if isinstance(picked_from, dict) else {}

        sample_id = pack.get("sample_id")
        variant_key = pack.get("variant_key")
        level = str((picked_from or {}).get("level", "INFO"))
        rule = str((picked_from or {}).get("rule", "rule"))

        with st.expander(
            f"{i}. [{level}] {rule} — {sample_id} | {variant_key}",
            expanded=bool(expand_details),
        ):
            st.markdown("### Trigger (group or raw alert)")
            st.json(trigger_alert)

            sev_exp = trigger_alert.get("severity_explanation", {})
            if sev_exp:
                with st.expander("Severity explanation", expanded=False):
                    st.json(sev_exp)

            sv = (picked_from or {}).get("sample_variants") or []
            st.caption(f"Sample variants in this group: {len(sv)} | Showing first: {min(len(sv), samples_per_group)}")
            if sv:
                st.dataframe(pd.DataFrame(sv[:samples_per_group]), use_container_width=True)

            st.markdown("### Why this variant was selected")
            evidence = (picked_from.get("top_alert") or {}).get("evidence") or picked_from.get("evidence") or {}

            why = {
                "rule": trigger_alert.get("rule"),
                "level": trigger_alert.get("level"),
                "severity": trigger_alert.get("severity"),
                "evidence": evidence,
            }
            st.json(why)

            bullets = []
            if evidence.get("late_emergent_flag"):
                bullets.append("Late-emergent flag is TRUE")
            if evidence.get("drift_flag"):
                bullets.append("Drift flag is TRUE")
            if evidence.get("suspect_fp_flag"):
                bullets.append("Suspect FP flag is TRUE")
            if evidence.get("n_timepoints") is not None:
                bullets.append(f"Observed in {evidence.get('n_timepoints')} timepoint(s)")
            if evidence.get("vaf_max") is not None:
                bullets.append(f"Max VAF = {evidence.get('vaf_max')}")
            if evidence.get("Gene"):
                bullets.append(f"Gene = {evidence.get('Gene')}")
            if evidence.get("concordance"):
                bullets.append(f"Concordance = {evidence.get('concordance')}")

            if bullets:
                st.markdown("**Selection highlights**")
                for b in bullets[:6]:
                    st.write(f"- {b}")

            st.markdown("### Investigator recommendation")
            decision = rec.get("decision")
            reason = rec.get("reason")
            if decision == "REVIEW_MANUALLY":
                st.warning(f"Decision: {decision} — {reason}")
            elif decision == "DISCARD":
                st.error(f"Decision: {decision} — {reason}")
            elif decision:
                st.info(f"Decision: {decision} — {reason}")
            else:
                st.info("No recommendation returned for this pack.")

            if show_debug and (not clean_mode):
                with st.expander("Raw recommendation JSON (debug)", expanded=False):
                    st.json(rec)

            st.markdown("### Flags (variant_flags)")
            flags_row = review.get("flags", {})
            if flags_row:
                st.dataframe(pd.DataFrame([flags_row]), use_container_width=True)
            else:
                st.info("No flags row found for this variant.")

            st.markdown("### Swarm (swarm_reports)")
            swarm_block = review.get("swarm", {})
            if isinstance(swarm_block, dict) and swarm_block.get("found") is False:
                st.info(swarm_block.get("note", "No swarm data."))
            else:
                payload = (swarm_block or {}).get("swarm", {})
                if payload:
                    meta_cols = ["final_label", "concern_score", "confidence_score", "Gene", "Protein_Change", "concordance"]
                    meta = {k: payload.get(k) for k in meta_cols if k in payload}
                    if meta:
                        st.dataframe(pd.DataFrame([meta]), use_container_width=True)
                    if payload.get("narrative"):
                        st.markdown("**Narrative:**")
                        st.write(payload["narrative"])

            st.markdown("### Clinical context (RAG)")
            rag_ctx = pack.get("clinical_context", {})
            if rag_ctx:
                st.json(rag_ctx)
            else:
                st.info("No external clinical knowledge retrieved for this variant.")

            st.markdown("### Liquid timeline (liquid_variants_std)")
            tl = review.get("timeline", {})
            points = (tl or {}).get("points", [])
            if points:
                tdf = pd.DataFrame(points)
                tp_order = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
                if "Timepoint" in tdf.columns:
                    tdf["tp_num"] = tdf["Timepoint"].map(tp_order).fillna(999)
                    tdf = tdf.sort_values("tp_num")

                fig = px.line(tdf, x="Timepoint", y="VAF", markers=True, title=f"VAF timeline — {variant_key}")
                st.plotly_chart(fig, use_container_width=True)

                st.download_button(
                    "Download timeline CSV",
                    data=tdf.drop(columns=[c for c in ["tp_num"] if c in tdf.columns]).to_csv(index=False).encode("utf-8"),
                    file_name=f"timeline_{sample_id}_{variant_key}.csv".replace("/", "_"),
                    mime="text/csv",
                    key=f"dl_timeline_{i}_{sample_id}_{variant_key}".replace("/", "_"),
                )
            else:
                st.info((tl or {}).get("note", "No liquid timeline available."))

            if show_debug and (not clean_mode):
                with st.expander("Raw pack JSON (debug)", expanded=False):
                    st.json(pack)
else:
    st.info("Details are hidden. Enable **Show investigation details** to inspect per-variant packs.")

st.download_button(
    "Download investigation packs (JSON)",
    data=json.dumps(packs, indent=2).encode("utf-8"),
    file_name="handshake_investigations.json",
    mime="application/json",
    key="dl_packs_json",
)
