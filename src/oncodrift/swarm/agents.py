from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import math

# Simple curated relevance list for breast cancer demo (expand later)
BREAST_RELEVANT_GENES = {
    "PIK3CA", "ESR1", "BRCA1", "BRCA2", "TP53", "ERBB2", "PTEN", "AKT1", "GATA3", "MAP3K1"
}

@dataclass
class AgentVote:
    agent: str
    concern: str          # "low" | "medium" | "high"
    confidence: str       # "low" | "medium" | "high"
    reason: str

def _level_to_num(level: str) -> int:
    return {"low": 1, "medium": 2, "high": 3}.get(level, 1)

def genomic_evidence_agent(gene: str, protein_change: str, concordance: str) -> AgentVote:
    gene_u = (gene or "").upper()
    if gene_u in BREAST_RELEVANT_GENES:
        concern = "high" if concordance in ("liquid_only", "shared") else "medium"
        conf = "medium"
        reason = f"{gene_u} is breast-cancer relevant; alteration {protein_change} warrants review."
    else:
        concern = "low"
        conf = "low"
        reason = f"{gene_u} not in curated breast relevance set (demo scope)."
    return AgentVote("genomic_evidence", concern, conf, reason)

def assay_reliability_agent(vaf_max: Optional[float], n_timepoints: Optional[int], suspect_fp_flag: bool) -> AgentVote:
    v = float(vaf_max) if vaf_max is not None and not math.isnan(vaf_max) else 0.0
    n = int(n_timepoints) if n_timepoints is not None else 0

    if suspect_fp_flag:
        return AgentVote(
            "assay_reliability",
            concern="low",
            confidence="high",
            reason="Flagged as suspect FP (artifact/ultra-low non-replicated signal)."
        )

    if n <= 1 and v < 0.005:
        return AgentVote("assay_reliability", "low", "high", f"Single timepoint and low VAF (max={v:.4f}); confirm if important.")
    if v >= 0.02 and n >= 2:
        return AgentVote("assay_reliability", "medium", "high", f"Replicated signal across timepoints with moderate VAF (max={v:.4f}).")
    return AgentVote("assay_reliability", "medium", "medium", f"VAF/max={v:.4f}, timepoints={n}; moderate technical confidence.")

def temporal_drift_agent(drift_flag: bool, late_emergent_flag: bool, vaf_min: Optional[float], vaf_max: Optional[float]) -> AgentVote:
    vmin = float(vaf_min) if vaf_min is not None and not math.isnan(vaf_min) else 0.0
    vmax = float(vaf_max) if vaf_max is not None and not math.isnan(vaf_max) else 0.0

    if late_emergent_flag:
        return AgentVote("temporal_drift", "high", "medium", "Late-emergent detection (first appears at last timepoint).")
    if drift_flag:
        return AgentVote("temporal_drift", "high", "high", f"Drift detected (min={vmin:.4f} → max={vmax:.4f}).")
    return AgentVote("temporal_drift", "low", "medium", "No meaningful drift across timepoints.")

def clinical_context_agent(concordance: str, gene: str) -> AgentVote:
    # In V1 we don't join full ER/PR/HER2. We use concordance + gene as context proxy.
    if concordance == "liquid_only" and gene.upper() in {"ESR1", "ERBB2"}:
        return AgentVote("clinical_context", "high", "medium", f"{gene.upper()} liquid-only may indicate evolving biology; correlate clinically.")
    if concordance == "tissue_only":
        return AgentVote("clinical_context", "medium", "medium", "Tissue-only finding; may reflect spatial heterogeneity or timing.")
    return AgentVote("clinical_context", "medium", "low", "Limited clinical context in V1; refine with ER/PR/HER2 in Phase 2.")
