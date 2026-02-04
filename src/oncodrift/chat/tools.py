from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union
import math
from oncodrift.chat.rag import retrieve_knowledge as _retrieve_knowledge
import pandas as pd


@dataclass
class ToolContext:
    flags: pd.DataFrame
    swarm: pd.DataFrame
    liquid: pd.DataFrame

# ---------------------------
# Sentinel Rule Registry
# ---------------------------

SENTINEL_RULES = {
    "late_emergent_single_timepoint": {
        "description": "Late-emergent variant observed at only one timepoint",
        "base_severity": 80,
        "level_map": {80: "CRITICAL"},
    },

    "drift_low_vaf": {
        "description": "Drift flagged but max VAF below noise threshold",
        "base_severity": 45,
        "level_map": {
            70: "CRITICAL",
            40: "WARNING",
            0: "INFO",
        },
    },

    "suspect_fp_hotspot_gene": {
        "description": "Multiple suspect false positives clustered in same gene",
        "base_severity": 35,
        "level_map": {
            60: "CRITICAL",
            30: "WARNING",
            0: "INFO",
        },
    },

    "no_swarm_support": {
        "description": "Variant has no swarm consensus coverage",
        "base_severity": 20,
        "level_map": {
            50: "WARNING",
            0: "INFO",
        },
    },
}

def calibrate_severity(
    rule_id: str,
    evidence: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Converts rule + evidence into numeric severity + alert level.
    """

    rule = SENTINEL_RULES.get(rule_id)
    if not rule:
        return {"severity": 0, "level": "INFO"}

    severity = int(rule["base_severity"])

    # ---------------------------
    # Evidence-based adjustments
    # ---------------------------

    # More timepoints → higher confidence
    n_tp = evidence.get("n_timepoints")
    if isinstance(n_tp, int) and n_tp >= 3:
        severity += 10

    # Higher VAF → higher severity
    vaf = evidence.get("vaf_max")
    if isinstance(vaf, (int, float)):
        if vaf >= 0.05:
            severity += 15
        elif vaf >= 0.02:
            severity += 8

    # Known resistance genes
    if evidence.get("Gene") in {"ESR1", "PIK3CA", "TP53"}:
        severity += 10

    # Cap
    severity = min(severity, 100)

    # ---------------------------
    # Map severity → level
    # ---------------------------
    level = "INFO"
    for cutoff, lvl in sorted(rule["level_map"].items(), reverse=True):
        if severity >= cutoff:
            level = lvl
            break

    return {
        "severity": severity,
        "level": level,
    }

def explain_severity(
    rule_id: str,
    evidence: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Returns a transparent explanation of how severity was computed.
    """

    rule = SENTINEL_RULES.get(rule_id)
    if not rule:
        return {"error": "Unknown rule"}

    base = int(rule["base_severity"])
    adjustments = []
    severity = base

    # --- Timepoints ---
    n_tp = evidence.get("n_timepoints")
    if isinstance(n_tp, int) and n_tp >= 3:
        severity += 10
        adjustments.append({
            "reason": "≥3 timepoints increase confidence",
            "delta": +10,
        })

    # --- VAF ---
    vaf = evidence.get("vaf_max")
    if isinstance(vaf, (int, float)):
        if vaf >= 0.05:
            severity += 15
            adjustments.append({
                "reason": "High VAF ≥ 5%",
                "delta": +15,
            })
        elif vaf >= 0.02:
            severity += 8
            adjustments.append({
                "reason": "Moderate VAF ≥ 2%",
                "delta": +8,
            })

    # --- Known resistance genes ---
    if evidence.get("Gene") in {"ESR1", "PIK3CA", "TP53"}:
        severity += 10
        adjustments.append({
            "reason": "Known resistance-associated gene",
            "delta": +10,
        })

    severity = min(severity, 100)

    # --- Level mapping ---
    level = "INFO"
    for cutoff, lvl in sorted(rule["level_map"].items(), reverse=True):
        if severity >= cutoff:
            level = lvl
            break

    return {
        "rule": rule_id,
        "description": rule["description"],
        "base_severity": base,
        "adjustments": adjustments,
        "final_severity": severity,
        "level": level,
    }

# ---------------------------
# Helpers
# ---------------------------
def _norm_list(x: Union[str, List[str], None]) -> Optional[List[str]]:
    if x is None:
        return None
    if isinstance(x, str):
        return [x]
    return [str(v) for v in x]


def _normalize_filters(filters: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize:
      - key aliases: late_only/drift_only/suspect_only -> *_flag
      - gene: uppercase list
      - concordance: lowercase list
      - sample_id: stripped string
      - final_label: lowercase str or list[str]
    """
    f = dict(filters or {})

    # key aliases
    if "late_only" in f and "late_emergent_flag" not in f:
        f["late_emergent_flag"] = bool(f.pop("late_only"))

    if "drift_only" in f and "drift_flag" not in f:
        f["drift_flag"] = bool(f.pop("drift_only"))

    if "suspect_only" in f and "suspect_fp_flag" not in f:
        f["suspect_fp_flag"] = bool(f.pop("suspect_only"))

    # normalize values
    if "gene" in f:
        genes = _norm_list(f["gene"])
        f["gene"] = [g.strip().upper() for g in genes] if genes else None

    if "concordance" in f:
        conc = _norm_list(f["concordance"])
        f["concordance"] = [c.strip().lower() for c in conc] if conc else None

    if "sample_id" in f and f["sample_id"] is not None:
        f["sample_id"] = str(f["sample_id"]).strip()

    # allow final_label as str or list
    if "final_label" in f and f["final_label"] is not None:
        if isinstance(f["final_label"], list):
            f["final_label"] = [str(x).strip().lower() for x in f["final_label"]]
        else:
            f["final_label"] = str(f["final_label"]).strip().lower()

    return f


def _to_bool_series(s: pd.Series) -> pd.Series:
    """
    Robust boolean casting for pandas BooleanDtype / bool / string-ish values.
    """
    if str(s.dtype) == "boolean" or s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def _resolve_variant_key(ctx: ToolContext, sample_id: str, variant_key_or_protein: str) -> Dict[str, Any]:
    """
    Accepts either:
      - canonical Variant_Key (e.g. 'ESR1|p.D538G')
      - protein change only (e.g. 'p.D538G')
      - suffix of Variant_Key (e.g. 'p.D538G' when Variant_Key endswith it)
    Resolves using variant_flags (authoritative) scoped to the sample.
    """
    v = (variant_key_or_protein or "").strip()

    df = ctx.flags[ctx.flags["Sample_ID"] == sample_id].copy()
    if len(df) == 0:
        return {
            "found": False,
            "variant_key": None,
            "candidates": [],
            "note": "Sample_ID not found in variant_flags.",
        }

    # 1) Exact Variant_Key match
    exact = df[df["Variant_Key"].astype(str) == v]
    if len(exact) == 1:
        vk = exact.iloc[0]["Variant_Key"]
        return {"found": True, "variant_key": vk, "candidates": [vk], "note": None}

    # 2) Protein_Change exact match (most common user input)
    if "Protein_Change" in df.columns:
        prot = df["Protein_Change"].astype(str).str.strip()
        prot_match = df[prot == v]
        if len(prot_match) == 1:
            vk = prot_match.iloc[0]["Variant_Key"]
            return {
                "found": True,
                "variant_key": vk,
                "candidates": [vk],
                "note": "Resolved from Protein_Change to Variant_Key.",
            }

    # 3) endswith fallback for formats like 'GENE|p.X'
    ends = df[df["Variant_Key"].astype(str).str.endswith(v)]
    if len(ends) == 1:
        vk = ends.iloc[0]["Variant_Key"]
        return {
            "found": True,
            "variant_key": vk,
            "candidates": [vk],
            "note": "Resolved by suffix match to Variant_Key.",
        }

    # Ambiguous or not found
    amb = []
    if "Protein_Change" in df.columns:
        prot = df["Protein_Change"].astype(str).str.strip()
        prot_match = df[prot == v]
        if len(prot_match) > 1:
            amb.extend(prot_match["Variant_Key"].astype(str).tolist())
    if len(ends) > 1:
        amb.extend(ends["Variant_Key"].astype(str).tolist())

    if len(amb) > 0:
        amb = sorted(set(amb))
        return {
            "found": False,
            "variant_key": None,
            "candidates": amb[:25],
            "note": "Ambiguous: multiple variants match this identifier for this sample.",
        }

    # fallback: show a few candidates to help the user
    cands = sorted(df["Variant_Key"].astype(str).unique().tolist())
    return {
        "found": False,
        "variant_key": None,
        "candidates": cands[:25],
        "note": "Variant not found for this sample. Provide full Variant_Key or a unique Protein_Change.",
    }


# ---------------------------
# Tools
# ---------------------------
def query_variants(ctx: ToolContext, filters: Dict[str, Any], limit: int = 200) -> Dict[str, Any]:
    """
    Query cohort variants from variant_flags (authoritative) + optional swarm enrichment.
    """
    f = _normalize_filters(filters)

    if not f:
        return {
            "row_count": int(len(ctx.flags)),
            "preview": [],
            "columns": list(ctx.flags.columns),
            "note": (
                "No filters were provided. Provide filters like "
                "gene='ESR1' and late_emergent_flag=true."
            ),
            "source": "variant_flags",
        }

    df = ctx.flags.copy()

    # Optional enrichment
    if ctx.swarm is not None and len(ctx.swarm) > 0:
        swarm_cols = [
            c
            for c in [
                "Sample_ID",
                "Variant_Key",
                "final_label",
                "concern_score",
                "confidence_score",
                "narrative",
                "votes_json",
            ]
            if c in ctx.swarm.columns
        ]
        if swarm_cols:
            df = df.merge(
                ctx.swarm[swarm_cols],
                on=["Sample_ID", "Variant_Key"],
                how="left",
                validate="many_to_one",
            )

    # sample_id
    if f.get("sample_id"):
        df = df[df["Sample_ID"] == f["sample_id"]]

    # gene
    if f.get("gene"):
        df_gene = df["Gene"].astype(str).str.strip().str.upper()
        df = df[df_gene.isin(f["gene"])]

    # concordance
    if f.get("concordance"):
        conc_norm = df["concordance"].astype(str).str.strip().str.lower()
        df = df[conc_norm.isin(f["concordance"])]

    # final_label (optional, requires swarm)
    if f.get("final_label") and "final_label" in df.columns:
        if isinstance(f["final_label"], list):
            df = df[df["final_label"].astype(str).str.lower().isin(f["final_label"])]
        else:
            df = df[df["final_label"].astype(str).str.lower() == f["final_label"]]

    # flags
    if f.get("drift_flag") is True and "drift_flag" in df.columns:
        df = df[_to_bool_series(df["drift_flag"])]

    if f.get("late_emergent_flag") is True and "late_emergent_flag" in df.columns:
        df = df[_to_bool_series(df["late_emergent_flag"])]

    if f.get("suspect_fp_flag") is True and "suspect_fp_flag" in df.columns:
        df = df[_to_bool_series(df["suspect_fp_flag"])]

    # stable ordering for demos
    sort_cols = [c for c in ["final_label", "concern_score", "vaf_max", "n_timepoints"] if c in df.columns]
    if sort_cols:
        df_out = df.sort_values(
            sort_cols,
            ascending=[True] + [False] * (len(sort_cols) - 1),
            na_position="last",
        ).head(limit)
    else:
        df_out = df.head(limit)

    return {
        "row_count": int(len(df)),
        "preview": df_out.to_dict(orient="records"),
        "columns": list(df_out.columns),
        "note": None,
        "source": "variant_flags (authoritative) + swarm_reports (optional enrichment)",
    }


def variant_timeline(ctx: ToolContext, sample_id: str, variant_key: str) -> Dict[str, Any]:
    res = _resolve_variant_key(ctx, sample_id, variant_key)
    if not res["found"]:
        return {
            "sample_id": sample_id,
            "variant_key": variant_key,
            "points": [],
            "n_timepoints": 0,
            "source": "liquid_variants_std",
            "note": res["note"],
            "candidates": res["candidates"],
        }

    canonical_vk = res["variant_key"]

    ts = ctx.liquid[(ctx.liquid["Sample_ID"] == sample_id) & (ctx.liquid["Variant_Key"] == canonical_vk)].copy()

    tp_order = {"T1": 1, "T2": 2, "T3": 3}
    if "Timepoint" in ts.columns:
        ts["tp_num"] = ts["Timepoint"].map(tp_order)
        ts = ts.sort_values("tp_num")

    def _safe_float(x):
        try:
            if x is None or (isinstance(x, float) and math.isnan(x)):
                return None
            return float(x)
        except Exception:
            return None

    points = []
    for _, r in ts.iterrows():
        points.append({"Timepoint": r.get("Timepoint"), "VAF": _safe_float(r.get("VAF"))})

    note = res.get("note")
    if len(ts) == 0:
        # If we resolved the key but liquid join returns nothing, it's a join-key / coverage issue.
        note = note or "No liquid timeline rows found for this Sample_ID + Variant_Key."

    return {
        "sample_id": sample_id,
        "variant_key": canonical_vk,
        "points": points,
        "n_timepoints": int(ts["Timepoint"].nunique()) if len(ts) else 0,
        "source": "liquid_variants_std",
        "note": note,
    }


def explain_variant(ctx: ToolContext, sample_id: str, variant_key: str) -> Dict[str, Any]:
    res = _resolve_variant_key(ctx, sample_id, variant_key)
    if not res["found"]:
        return {
            "found": False,
            "source": "swarm_reports",
            "note": res["note"],
            "candidates": res["candidates"],
        }

    canonical_vk = res["variant_key"]

    sr = ctx.swarm[(ctx.swarm["Sample_ID"] == sample_id) & (ctx.swarm["Variant_Key"] == canonical_vk)]
    if len(sr) == 0:
        return {
            "found": False,
            "source": "swarm_reports",
            "note": "No swarm report found for this Sample_ID + Variant_Key (coverage gap).",
            "variant_key": canonical_vk,
        }

    row = sr.iloc[0].to_dict()
    keys = ["final_label","concern_score","confidence_score","narrative","votes_json","Gene","Protein_Change","concordance"]
    payload = {k: row.get(k) for k in keys}

    return {
        "found": True,
        "variant_key": canonical_vk,
        "swarm": payload,
        "source": "swarm_reports",
        "note": res.get("note"),
    }


def drilldown_variants(ctx: ToolContext, filters: Dict[str, Any], top_n: int = 5) -> Dict[str, Any]:
    """
    Deterministic drilldown:
      - Applies filters strictly on variant_flags (authoritative)
      - Optionally filters by final_label via swarm join
      - Picks representative cases deterministically by concern_score/vaf_max/n_timepoints
      - Returns applied_filters + cases + timelines
    """
    f = _normalize_filters(filters)

    df = ctx.flags.copy()
    applied: Dict[str, Any] = {}

    # gene
    if f.get("gene"):
        gene_norm = df["Gene"].astype(str).str.upper()
        df = df[gene_norm.isin(f["gene"])]
        applied["gene"] = f["gene"]

    # concordance
    if f.get("concordance"):
        conc_norm = df["concordance"].astype(str).str.lower()
        df = df[conc_norm.isin(f["concordance"])]
        applied["concordance"] = f["concordance"]

    # sample_id
    if f.get("sample_id"):
        df = df[df["Sample_ID"] == f["sample_id"]]
        applied["sample_id"] = f["sample_id"]

    # flags
    for flag_col in ["late_emergent_flag", "drift_flag", "suspect_fp_flag"]:
        if f.get(flag_col) is True and flag_col in df.columns:
            df = df[_to_bool_series(df[flag_col])]
            applied[flag_col] = True

    # final_label (requires swarm)
    if f.get("final_label"):
        df = df.merge(
            ctx.swarm[["Sample_ID", "Variant_Key", "final_label"]],
            on=["Sample_ID", "Variant_Key"],
            how="left",
        )
        fl = df["final_label"].astype(str).str.lower()
        if isinstance(f["final_label"], list):
            df = df[fl.isin(f["final_label"])]
            applied["final_label"] = f["final_label"]
        else:
            df = df[fl == f["final_label"]]
            applied["final_label"] = f["final_label"]

    # join swarm for ranking + output fields
    df2 = df.merge(
        ctx.swarm[["Sample_ID","Variant_Key","concern_score","confidence_score","final_label","narrative"]],
        on=["Sample_ID","Variant_Key"],
        how="left",
    )

    if len(df2) == 0:
        return {
            "applied_filters": applied,
            "row_count": 0,
            "cases": [],
            "timelines": [],
            "note": "No cases match the filters.",
        }

    df2 = df2.sort_values(
        by=["concern_score", "vaf_max", "n_timepoints"],
        ascending=[False, False, False],
        na_position="last",
    ).head(int(top_n))

    cases_cols = [
        "Sample_ID","Variant_Key","Gene","Protein_Change","concordance",
        "late_emergent_flag","suspect_fp_flag","drift_flag","vaf_min","vaf_max","n_timepoints",
        "final_label","concern_score","confidence_score",
    ]
    cases_cols = [c for c in cases_cols if c in df2.columns]
    cases = df2[cases_cols].to_dict(orient="records")

    tl = ctx.liquid.merge(
        df2[["Sample_ID","Variant_Key"]],
        on=["Sample_ID","Variant_Key"],
        how="inner",
    )
    timelines_cols = [c for c in ["Sample_ID","Variant_Key","Timepoint","VAF"] if c in tl.columns]
    timelines = tl[timelines_cols].to_dict(orient="records")

    note = None
    if len(timelines) == 0:
        note = "No timelines returned (check liquid_variants_std join keys Sample_ID + Variant_Key)."

    return {
        "applied_filters": applied,
        "row_count": int(len(df2)),
        "cases": cases,
        "timelines": timelines,
        "note": note,
    }


def review_variant(ctx: ToolContext, sample_id: str, variant_key: str) -> Dict[str, Any]:
    """
    Step-2 deep dive object:
      - flags row (authoritative)
      - swarm consensus + votes (if present)
      - VAF timeline (if present)
    Accepts variant_key as canonical Variant_Key or Protein_Change; resolves via variant_flags.
    """
    res = _resolve_variant_key(ctx, sample_id, variant_key)
    if not res["found"]:
        return {
            "sample_id": sample_id,
            "variant_key": variant_key,
            "flags": {},
            "swarm": {"found": False, "source": "swarm_reports", "note": res["note"], "candidates": res["candidates"]},
            "timeline": {"sample_id": sample_id, "variant_key": variant_key, "points": [], "n_timepoints": 0, "source": "liquid_variants_std", "note": res["note"], "candidates": res["candidates"]},
            "sources": ["variant_flags", "swarm_reports", "liquid_variants_std"],
        }

    canonical_vk = res["variant_key"]

    # flags (authoritative)
    flags_df = ctx.flags[(ctx.flags["Sample_ID"] == sample_id) & (ctx.flags["Variant_Key"] == canonical_vk)]
    flags_row = flags_df.iloc[0].to_dict() if len(flags_df) else {}

    exp = explain_variant(ctx, sample_id=sample_id, variant_key=canonical_vk)
    tl = variant_timeline(ctx, sample_id=sample_id, variant_key=canonical_vk)

    return {
        "sample_id": sample_id,
        "variant_key": canonical_vk,
        "resolution_note": res.get("note"),
        "flags": flags_row,
        "swarm": exp,
        "timeline": tl,
        "sources": ["variant_flags", "swarm_reports", "liquid_variants_std"],
    }

def retrieve_knowledge_tool(ctx: ToolContext, query: str, top_k: int = 5, doc_filter: List[str] | None = None) -> Dict[str, Any]:
    # ctx unused but keeps tool signature consistent
    return _retrieve_knowledge(query=query, top_k=top_k, doc_filter=doc_filter)

def investigate(
    ctx: ToolContext,
    query: str,
    top_n: int = 3,
) -> Dict[str, Any]:
    """
    Cohort Investigator Agent (deterministic)

    Goal:
      - Convert a high-level question into a structured cohort investigation
      - Run multi-step tool orchestration
      - Return a single explainable report

    Steps:
      1) Infer filters from query
      2) Drill down to representative variants
      3) Run per-variant deep review
    """

    q = (query or "").lower()

    # ---------------------------
    # STEP 1: Infer filters (deterministic)
    # ---------------------------
    filters: Dict[str, Any] = {}

    # Gene detection (reuse canonical genes)
    for g in ["ESR1", "TP53", "PIK3CA", "BRCA1", "BRCA2", "ERBB2"]:
        if g.lower() in q:
            filters["gene"] = g
            break

    # Intent flags
    if "late" in q and "emerg" in q:
        filters["late_emergent_flag"] = True

    if "drift" in q or "drifting" in q or "rising" in q:
        filters["drift_flag"] = True

    if "suspect" in q or "false positive" in q or "artifact" in q:
        filters["suspect_fp_flag"] = True

    # Guardrail: investigator must have *some* constraint
    if not filters:
        return {
            "found": False,
            "note": (
                "Investigator requires at least one constraint "
                "(gene, late emergent, drift, or suspect FP)."
            ),
            "query": query,
        }

    # ---------------------------
    # STEP 2: Drilldown (case selection)
    # ---------------------------
    drill = drilldown_variants(
        ctx,
        filters=filters,
        top_n=int(top_n),
    )

    cases = drill.get("cases", [])
    applied_filters = drill.get("applied_filters") or filters

    if not cases:
        return {
            "found": False,
            "query": query,
            "applied_filters": applied_filters,
            "note": "No variants matched investigator filters.",
        }

    # ---------------------------
    # STEP 3: Per-variant deep dive
    # ---------------------------
    reviews = []

    for c in cases:
        sample_id = c.get("Sample_ID")
        variant_key = c.get("Variant_Key")

        if not sample_id or not variant_key:
            continue

        rv = review_variant(
            ctx,
            sample_id=sample_id,
            variant_key=variant_key,
        )

        reviews.append(rv)

    # ---------------------------
    # STEP 4: Structured report
    # ---------------------------
    return {
        "found": True,
        "query": query,
        "applied_filters": applied_filters,
        "n_candidates": len(cases),
        "cases": cases,
        "reviews": reviews,
        "sources": [
            "variant_flags",
            "swarm_reports",
            "liquid_variants_std",
        ],
    }
def _alert_group_key(a: Dict[str, Any], mode: str = "rule_variant") -> str:
    """
    mode:
      - rule_variant: rule + Variant_Key (best default)
      - rule_gene: rule + Gene
      - rule_only: rule only
    """
    rule = str(a.get("rule") or "")
    gene = str(a.get("Gene") or (a.get("evidence") or {}).get("Gene") or "")
    vk = str(a.get("Variant_Key") or "")

    if mode == "rule_gene":
        return f"{rule}||{gene}"
    if mode == "rule_only":
        return f"{rule}"
    # default
    return f"{rule}||{vk}"


def aggregate_alerts(
    alerts: List[Dict[str, Any]],
    mode: str = "rule_variant",
    max_samples_per_group: int = 25,
) -> List[Dict[str, Any]]:
    """
    Turns noisy variant-level alerts into aggregated groups.
    Keeps a sample list for each group and the top severity.
    """
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for a in alerts or []:
        k = _alert_group_key(a, mode=mode)
        buckets.setdefault(k, []).append(a)

    out: List[Dict[str, Any]] = []
    for k, items in buckets.items():
        # top severity + level
        def _sev(x):
            try:
                return int(x.get("severity", 0))
            except Exception:
                return 0

        items_sorted = sorted(items, key=_sev, reverse=True)
        top = items_sorted[0]

        # collect sample variants (variant-level identifiers)
        samples = []
        for it in items_sorted:
            sid = it.get("Sample_ID")
            vk = it.get("Variant_Key")
            if sid and vk:
                samples.append({"Sample_ID": sid, "Variant_Key": vk, "severity": _sev(it), "level": it.get("level")})

        # de-dupe sample list
        seen = set()
        uniq = []
        for s in samples:
            key = (s["Sample_ID"], s["Variant_Key"])
            if key in seen:
                continue
            seen.add(key)
            uniq.append(s)

        out.append({
            "group_key": k,
            "rule": top.get("rule"),
            "Gene": top.get("Gene"),
            "Variant_Key": top.get("Variant_Key"),
            "level": top.get("level"),
            "severity": top.get("severity"),
            "count": len(items),
            "top_alert": top,
            "sample_variants": uniq[: int(max_samples_per_group)],
        })

    # sort groups by severity desc then count desc
    def _score(g):
        try:
            return (int(g.get("severity", 0)), int(g.get("count", 0)))
        except Exception:
            return (0, 0)

    out = sorted(out, key=_score, reverse=True)
    return out

# ---------------------------
# Sentinel Alerts + Handshake
# ---------------------------
def sentinel_alerts(
    ctx: ToolContext,
    thresholds: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Deterministic cohort-wide alert generation
    using rule registry + calibrated severity.
    """

    t = thresholds or {}
    min_fp_hotspot = int(t.get("min_fp_hotspot", 3))
    max_drift_low_vaf = float(t.get("max_drift_low_vaf", 0.01))
    max_cases_per_rule = int(t.get("max_cases_per_rule", 200))

    alerts: List[Dict[str, Any]] = []

    def _emit(rule_id: str, base: Dict[str, Any], evidence: Dict[str, Any]):

        sev = calibrate_severity(rule_id, evidence)
        exp = explain_severity(rule_id, evidence)

        alerts.append({
                "rule": rule_id,
            "severity": sev["severity"],
            "level": sev["level"],
            "severity_explanation": exp,
            **base,
            "evidence": evidence,
                })


    # -------------------------------------------------
    # 1) Late-emergent but single timepoint
    # -------------------------------------------------
    if {"late_emergent_flag", "n_timepoints"}.issubset(ctx.flags.columns):
        le = ctx.flags[
            (ctx.flags["late_emergent_flag"] == True) &
            (ctx.flags["n_timepoints"] < 2)
        ].head(max_cases_per_rule)

        for _, r in le.iterrows():
            evidence = {
                "late_emergent_flag": True,
                "n_timepoints": int(r.get("n_timepoints") or 0),
                "vaf_max": r.get("vaf_max"),
                "Gene": r.get("Gene"),
                "concordance": r.get("concordance"),
            }

            _emit(
                "late_emergent_single_timepoint",
                {
                    "Sample_ID": r.get("Sample_ID"),
                    "Variant_Key": r.get("Variant_Key"),
                    "Gene": r.get("Gene"),
                    "source": "variant_flags",
                },
                evidence,
            )

    # -------------------------------------------------
    # 2) Drift flagged but low VAF
    # -------------------------------------------------
    if {"drift_flag", "vaf_max"}.issubset(ctx.flags.columns):
        drift = ctx.flags[
            (ctx.flags["drift_flag"] == True) &
            (ctx.flags["vaf_max"] < max_drift_low_vaf)
        ].head(max_cases_per_rule)

        for _, r in drift.iterrows():
            evidence = {
                "drift_flag": True,
                "vaf_max": r.get("vaf_max"),
                "threshold_vaf_max": max_drift_low_vaf,
                "n_timepoints": int(r.get("n_timepoints") or 0),
                "Gene": r.get("Gene"),
            }

            _emit(
                "drift_low_vaf",
                {
                    "Sample_ID": r.get("Sample_ID"),
                    "Variant_Key": r.get("Variant_Key"),
                    "Gene": r.get("Gene"),
                    "source": "variant_flags",
                },
                evidence,
            )

    # -------------------------------------------------
    # 3) Suspect FP hotspot gene
    # -------------------------------------------------
    if {"suspect_fp_flag", "Gene"}.issubset(ctx.flags.columns):
        fp = ctx.flags[ctx.flags["suspect_fp_flag"] == True]
        if len(fp) > 0:
            counts = fp.groupby("Gene").size().sort_values(ascending=False)

            for gene, cnt in counts.items():
                if int(cnt) >= min_fp_hotspot:
                    evidence = {
                        "Gene": gene,
                        "observed": int(cnt),
                        "min_fp_hotspot": min_fp_hotspot,
                    }

                    _emit(
                        "suspect_fp_hotspot_gene",
                        {
                            "Gene": gene,
                            "count": int(cnt),
                            "source": "variant_flags",
                        },
                        evidence,
                    )

    # -------------------------------------------------
    # 4) No swarm support
    # -------------------------------------------------
    if ctx.swarm is not None and len(ctx.swarm) > 0:
        merged = ctx.flags.merge(
            ctx.swarm[["Sample_ID", "Variant_Key"]],
            on=["Sample_ID", "Variant_Key"],
            how="left",
            indicator=True,
        )

        no_swarm = merged[merged["_merge"] == "left_only"].head(max_cases_per_rule)

        for _, r in no_swarm.iterrows():
            evidence = {
                "swarm_match": False,
                "Gene": r.get("Gene"),
            }

            _emit(
                "no_swarm_support",
                {
                    "Sample_ID": r.get("Sample_ID"),
                    "Variant_Key": r.get("Variant_Key"),
                    "Gene": r.get("Gene"),
                    "source": "swarm_reports",
                },
                evidence,
            )
    # ✅ aggregated view for UI (deduped)
    alerts_agg = aggregate_alerts(
        alerts,
        mode=str(t.get("group_mode", "rule_variant")),
        max_samples_per_group=int(t.get("max_samples_per_group", 25)),
    )

    return {
        "found": True,
        "n_alerts": len(alerts),
        "n_groups": len(alerts_agg),
        "thresholds": {
            "min_fp_hotspot": min_fp_hotspot,
            "max_drift_low_vaf": max_drift_low_vaf,
            "max_cases_per_rule": max_cases_per_rule,
            "group_mode": str(t.get("group_mode", "rule_variant")),
            "max_samples_per_group": int(t.get("max_samples_per_group", 25)),
        },
        "alerts_raw": alerts,        # variant-level
        "alerts_agg": alerts_agg,    # grouped
        "sources": ["variant_flags", "swarm_reports"],
    }
    
def _jsonable(x: Any) -> Any:
    """
    Convert numpy/pandas scalars + nested structures into JSON-safe Python types.
    """
    try:
        import numpy as np  # type: ignore
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
    except Exception:
        pass

    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x
def _rag_query_from_review(rv: Dict[str, Any]) -> str:
    flags = rv.get("flags", {}) or {}
    gene = flags.get("Gene") or ""
    prot = flags.get("Protein_Change") or ""
    vk = rv.get("variant_key") or ""
    # Minimal, stable query (Approach A)
    parts = [p for p in [gene, prot, vk] if p]
    base = " ".join(parts).strip()
    if not base:
        base = "oncology variant clinical significance"
    return f"{base} clinical significance resistance therapy"


def investigate_alerts(
    ctx: ToolContext,
    alerts: List[Dict[str, Any]],
    min_severity: int = 70,
    max_investigations: int = 10,
    samples_per_group: int = 3,
    strategy: str = "top_severity",          # NEW: "top_severity" | "balanced_rules"
    max_per_gene: int = 999,                # NEW
    max_per_rule: int = 999,                # NEW
) -> Dict[str, Any]:
    """
    Handshake that supports:
      - raw alerts (variant-level)
      - aggregated alerts (contain sample_variants list)

    Strategies:
      - top_severity: old behavior (severity-first)
      - balanced_rules: rule-weighted round-robin (prevents one rule dominating)
    """

    unresolved: List[Dict[str, Any]] = []

    def _sev(a):
        try:
            return int(a.get("severity", 0))
        except Exception:
            return 0

    def _rule(a):
        return str(a.get("rule") or "unknown_rule")

    def _gene_from_variant(sample_id: str, variant_key: str) -> str:
        # Prefer gene in flags for this specific variant (authoritative)
        try:
            hit = ctx.flags[(ctx.flags["Sample_ID"] == sample_id) & (ctx.flags["Variant_Key"] == variant_key)]
            if len(hit):
                g = hit.iloc[0].get("Gene")
                return str(g) if g is not None else ""
        except Exception:
            pass
        # fallback: try infer from Variant_Key prefix
        if isinstance(variant_key, str) and "|" in variant_key:
            return variant_key.split("|", 1)[0]
        return ""

    def _pairs_from_alert(a: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Return a list of candidate (Sample_ID, Variant_Key) pairs from:
          - aggregated group alert: uses sample_variants
          - raw alert: uses Sample_ID/Variant_Key
        Each returned item carries a 'picked_from' reference for traceability.
        """
        out = []

        # aggregated
        if a.get("sample_variants"):
            sv = (a.get("sample_variants") or [])[: int(samples_per_group)]
            for s in sv:
                sid = s.get("Sample_ID")
                vk = s.get("Variant_Key")
                if sid and vk:
                    out.append({
                        "picked_from": a,
                        "Sample_ID": sid,
                        "Variant_Key": vk,
                        "rule": _rule(a),
                        "severity": _sev(a),
                    })
            return out

        # raw
        if a.get("Sample_ID") and a.get("Variant_Key"):
            out.append({
                "picked_from": a,
                "Sample_ID": a["Sample_ID"],
                "Variant_Key": a["Variant_Key"],
                "rule": _rule(a),
                "severity": _sev(a),
            })
            return out

        unresolved.append(a)
        return out

    # -------------------------
    # 1) Filter by severity
    # -------------------------
    eligible = [a for a in (alerts or []) if _sev(a) >= int(min_severity)]
    if not eligible:
        return {
            "found": True,
            "strategy": strategy,
            "min_severity": int(min_severity),
            "n_input_alerts": len(alerts or []),
            "n_selected_variants": 0,
            "n_investigated": 0,
            "investigations": [],
            "unresolved_alerts": unresolved,
            "sources": ["variant_flags", "swarm_reports", "liquid_variants_std"],
            "note": "No alerts met min_severity.",
        }

    # -------------------------
    # 2) Build candidate pairs
    # -------------------------
    # Expand each alert/group to candidate pairs
    expanded_pairs: List[Dict[str, Any]] = []
    for a in eligible:
        expanded_pairs.extend(_pairs_from_alert(a))

    # Safety: if everything was unresolved
    if not expanded_pairs:
        return {
            "found": True,
            "strategy": strategy,
            "min_severity": int(min_severity),
            "n_input_alerts": len(alerts or []),
            "n_selected_variants": 0,
            "n_investigated": 0,
            "investigations": [],
            "unresolved_alerts": unresolved,
            "sources": ["variant_flags", "swarm_reports", "liquid_variants_std"],
            "note": "No variant-level pairs could be formed from alerts.",
        }

    # Dedupe expanded pairs by (Sample_ID, Variant_Key) keeping highest severity
    best = {}
    for x in expanded_pairs:
        k = (x["Sample_ID"], x["Variant_Key"])
        if k not in best or int(x.get("severity", 0)) > int(best[k].get("severity", 0)):
            best[k] = x
    expanded_pairs = list(best.values())

    # -------------------------
    # 3) Selection strategy
    # -------------------------
    selected: List[Dict[str, Any]] = []
    seen_pairs = set()
    gene_counts: Dict[str, int] = {}
    rule_counts: Dict[str, int] = {}

    def _can_take(x: Dict[str, Any]) -> bool:
        k = (x["Sample_ID"], x["Variant_Key"])
        if k in seen_pairs:
            return False

        r = str(x.get("rule") or "unknown_rule")
        if rule_counts.get(r, 0) >= int(max_per_rule):
            return False

        g = _gene_from_variant(x["Sample_ID"], x["Variant_Key"])
        if g:
            if gene_counts.get(g, 0) >= int(max_per_gene):
                return False

        return True

    def _take(x: Dict[str, Any]):
        k = (x["Sample_ID"], x["Variant_Key"])
        seen_pairs.add(k)

        r = str(x.get("rule") or "unknown_rule")
        rule_counts[r] = rule_counts.get(r, 0) + 1

        g = _gene_from_variant(x["Sample_ID"], x["Variant_Key"])
        if g:
            gene_counts[g] = gene_counts.get(g, 0) + 1

        selected.append(x)

    if str(strategy).lower() == "balanced_rules":
        # Group candidates by rule
        by_rule: Dict[str, List[Dict[str, Any]]] = {}
        for x in expanded_pairs:
            by_rule.setdefault(str(x.get("rule") or "unknown_rule"), []).append(x)

        # Sort within each rule by severity desc
        for r in by_rule:
            by_rule[r] = sorted(by_rule[r], key=lambda z: int(z.get("severity", 0)), reverse=True)

        # Sort rules themselves by their top severity desc
        rules_sorted = sorted(
            by_rule.keys(),
            key=lambda r: int(by_rule[r][0].get("severity", 0)) if by_rule.get(r) else 0,
            reverse=True,
        )

        # Round-robin: take 1 from each rule repeatedly until max reached
        made_progress = True
        while len(selected) < int(max_investigations) and made_progress:
            made_progress = False
            for r in rules_sorted:
                if len(selected) >= int(max_investigations):
                    break
                if not by_rule.get(r):
                    continue

                # pop next viable within this rule
                while by_rule[r]:
                    cand = by_rule[r].pop(0)
                    if _can_take(cand):
                        _take(cand)
                        made_progress = True
                        break

    else:
        # Default: top severity (global)
        expanded_pairs = sorted(expanded_pairs, key=lambda z: int(z.get("severity", 0)), reverse=True)
        for x in expanded_pairs:
            if len(selected) >= int(max_investigations):
                break
            if _can_take(x):
                _take(x)

    # -------------------------
    # 4) Investigate selected
    # -------------------------
    investigations = []
    for x in selected:
        rv = review_variant(ctx, sample_id=x["Sample_ID"], variant_key=x["Variant_Key"])
        rec = investigator_recommendation(rv)
        # Always carry selection context + make it JSON-safe for Streamlit
        _picked = x.get("picked_from")
        if not isinstance(_picked, dict) or len(_picked) == 0:
            _picked = {
        "rule": x.get("rule"),
        "severity": x.get("severity"),
        "note": "picked_from missing; fallback constructed from selection row",
        }
        
            # --- RAG clinical context (NEW) ---
        rag_query = _rag_query_from_review(rv)
        try:
            rag_result = retrieve_knowledge_tool(ctx, query=rag_query, top_k=5, doc_filter=None)
            # optional: attach query for UI traceability
            if isinstance(rag_result, dict):
                rag_result["query_used"] = rag_query
        except Exception as e:
            rag_result = {"query_used": rag_query, "error": str(e), "hits": []}

        investigations.append({
    "picked_from": _jsonable(_picked),
    "sample_id": x["Sample_ID"],
    "variant_key": x["Variant_Key"],
    "review": rv,
    "recommendation": rec,
    "clinical_context": rag_result
        })

    return {
        "found": True,
        "strategy": str(strategy),
        "min_severity": int(min_severity),
        "n_input_alerts": len(alerts or []),
        "n_selected_variants": len(selected),
        "n_investigated": len(investigations),
        "investigations": investigations,
        "unresolved_alerts": unresolved,
        "selection_stats": {
            "rule_counts": rule_counts,
            "gene_counts": gene_counts,
            "max_per_rule": int(max_per_rule),
            "max_per_gene": int(max_per_gene),
        },
        "sources": ["variant_flags", "swarm_reports", "liquid_variants_std"],
    }

def investigator_recommendation(review: Dict[str, Any]) -> Dict[str, Any]:
    flags = review.get("flags", {})
    swarm = review.get("swarm", {}).get("swarm", {})
    timeline = review.get("timeline", {})

    gene = flags.get("Gene")
    vaf = flags.get("vaf_max", 0) or 0
    n_tp = flags.get("n_timepoints", 0) or 0
    final_label = swarm.get("final_label")

    # --- Rules ---
    if gene in {"ESR1", "PIK3CA", "TP53"} and vaf >= 0.02 and n_tp == 1:
        return {
            "decision": "REVIEW_MANUALLY",
            "reason": "Resistance-associated gene with late emergent signal ≥2% VAF",
        }

    if final_label == "likely_artifact" and vaf < 0.005:
        return {
            "decision": "DISCARD",
            "reason": "Low VAF and swarm consensus indicates artifact",
        }

    return {
        "decision": "MONITOR",
        "reason": "Insufficient evidence for immediate action",
    }
