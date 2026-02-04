from pathlib import Path
import pandas as pd
import json

from oncodrift.swarm.agents import (
    genomic_evidence_agent,
    assay_reliability_agent,
    temporal_drift_agent,
    clinical_context_agent,
)
from oncodrift.swarm.aggregate import aggregate_votes

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

def main():
    flags = pd.read_parquet(PROCESSED / "variant_flags.parquet")

    rows = []
    for _, r in flags.iterrows():
        gene = r.get("Gene")
        prot = r.get("Protein_Change")
        concord = r.get("concordance")
        drift = bool(r.get("drift_flag")) if r.get("drift_flag") is not None else False
        late = bool(r.get("late_emergent_flag")) if r.get("late_emergent_flag") is not None else False
        suspect = bool(r.get("suspect_fp_flag")) if r.get("suspect_fp_flag") is not None else False

        votes = [
            genomic_evidence_agent(gene, prot, concord),
            assay_reliability_agent(r.get("vaf_max"), r.get("n_timepoints"), suspect),
            temporal_drift_agent(drift, late, r.get("vaf_min"), r.get("vaf_max")),
            clinical_context_agent(concord, gene),
        ]

        res = aggregate_votes(votes)

        votes_payload = [
        {"agent": v.agent, "concern": v.concern, "confidence": v.confidence, "reason": v.reason}
        for v in res.votes
        ]

        rows.append({
            "Sample_ID": r.get("Sample_ID"),
            "Variant_Key": r.get("Variant_Key"),
            "Gene": gene,
            "Protein_Change": prot,
            "concordance": concord,
            "drift_flag": drift,
            "late_emergent_flag": late,
            "suspect_fp_flag": suspect,
            "concern_score": res.concern_score,
            "confidence_score": res.confidence_score,
            "final_label": res.final_label,
            "narrative": res.narrative,
            "votes_json": json.dumps(votes_payload, ensure_ascii=False)
        })

    out = pd.DataFrame(rows)
    out.to_parquet(PROCESSED / "swarm_reports.parquet", index=False)
    print("✅ Saved:", PROCESSED / "swarm_reports.parquet", "shape=", out.shape)

if __name__ == "__main__":
    main()
