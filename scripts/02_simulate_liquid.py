from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SYNTH = ROOT / "data" / "synthetic"
SYNTH.mkdir(parents=True, exist_ok=True)

N_TIMEPOINTS = 3
TIMEPOINTS = ["T1", "T2", "T3"]

def simulate_liquid():
    mut = pd.read_parquet(PROCESSED / "mutations.parquet")

    # Anchor identifiers
    gene_col = "Hugo_Symbol"
    sample_col = "Tumor_Sample_Barcode"
    protein_col = "HGVSp_Short"

    records = []

    rng = np.random.default_rng(123)

    for _, row in mut.iterrows():
        base_vaf = row["VAF_BASELINE"]

        # Skip rows without baseline (shouldn't happen, but safe)
        if pd.isna(base_vaf):
            continue

        # Scale tissue baseline down to liquid baseline
        liquid_start = base_vaf * rng.uniform(0.05, 0.2)

        # Drift multiplier (some drift, some stable)
        drift_factor = rng.choice([0.9, 1.0, 1.2, 1.5], p=[0.2, 0.4, 0.3, 0.1])

        for i, tp in enumerate(TIMEPOINTS):
            vaf = liquid_start * (drift_factor ** i)

            # Add small noise
            vaf = max(vaf + rng.normal(0, 0.002), 0)

            records.append({
                "Tumor_Sample_Barcode": row[sample_col],
                "Gene": row[gene_col],
                "Protein_Change": row[protein_col],
                "Timepoint": tp,
                "VAF_LIQUID": round(vaf, 5),
                "Origin": "baseline"
            })

        # ---- Late-emerging mutation (only once per row, probabilistic) ----
        if rng.random() < 0.05:  # 5% chance
            records.append({
                "Tumor_Sample_Barcode": row[sample_col],
                "Gene": "ESR1",
                "Protein_Change": "p.D538G",
                "Timepoint": "T3",
                "VAF_LIQUID": round(rng.uniform(0.005, 0.03), 5),
                "Origin": "late_emergent"
            })

        # ---- One-off artifact (suspect false positive) ----
        if rng.random() < 0.03:  # 3% chance
            records.append({
                "Tumor_Sample_Barcode": row[sample_col],
                "Gene": row[gene_col],
                "Protein_Change": "p.ARTIFACT",   # forces unique Variant_Key
                "Timepoint": rng.choice(TIMEPOINTS),
                "VAF_LIQUID": round(rng.uniform(0.0005, 0.002), 5),
                "Origin": "artifact"
            })

    liquid_df = pd.DataFrame(records)
    liquid_df.to_parquet(SYNTH / "liquid_variants.parquet", index=False)

    print(f"✅ Generated liquid biopsy variants: {liquid_df.shape}")
    print(f"Saved to {SYNTH / 'liquid_variants.parquet'}")

if __name__ == "__main__":
    simulate_liquid()
