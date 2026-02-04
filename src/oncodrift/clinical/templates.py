GENE_BLURBS = {
  "ESR1": "ESR1 alterations in breast cancer are often associated with endocrine resistance and evolving tumor biology, especially in ER+ disease.",
  "PIK3CA": "PIK3CA mutations activate PI3K/AKT signaling and are common in HR+ breast cancer; interpretation depends on context and assay confidence.",
  "TP53": "TP53 is a tumor suppressor; alterations can reflect genomic instability and may correlate with aggressive biology depending on tumor subtype."
}

def clinical_summary(gene: str, concordance: str, late: bool, drift: bool, suspect: bool) -> str:
    gene_u = (gene or "").upper()
    base = GENE_BLURBS.get(gene_u, f"{gene_u} is a cancer-relevant gene; interpret in clinical context.")

    flags = []
    if concordance == "liquid_only": flags.append("liquid-only detection (tissue discordance possible)")
    if late: flags.append("late-emergent pattern (appears at later timepoint)")
    if drift: flags.append("drift pattern (VAF increasing over time)")
    if suspect: flags.append("suspect artifact (low-confidence / possible false positive)")

    if not flags:
        flags_txt = "no special temporal/QC flags."
    else:
        flags_txt = "; ".join(flags) + "."

    # Important: no drug/treatment claims.
    return f"{base} Current evidence flags: {flags_txt} Recommend correlation with assay QC and clinical context."
