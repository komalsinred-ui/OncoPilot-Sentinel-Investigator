from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SYNTH = ROOT / "data" / "synthetic"
OUT = PROCESSED
OUT.mkdir(parents=True, exist_ok=True)

# thresholds (tune later)
SUSPECT_VAF_THRESHOLD = 0.002   # 0.2%
MEANINGFUL_VAF_THRESHOLD = 0.005  # 0.5% for "liquid-only driver" style filters (optional)

def build_variant_key(df: pd.DataFrame, gene_col: str, prot_col: str) -> pd.Series:
    gene = df[gene_col].fillna("").astype(str).str.upper().str.strip()
    prot = df[prot_col].fillna("").astype(str).str.strip()
    return gene + "|" + prot

def main():
    tissue = pd.read_parquet(PROCESSED / "mutations.parquet")
    liquid = pd.read_parquet(SYNTH / "liquid_variants.parquet")

    # ---- Standardize tissue table ----
    # Columns expected in tissue
    tissue_std = tissue.copy()
    tissue_std["Gene"] = tissue_std["Hugo_Symbol"]
    tissue_std["Protein_Change"] = tissue_std["HGVSp_Short"].fillna("NA")
    tissue_std["Assay"] = "tissue"
    # sample id is our anchor; patient id mapping can come later from clinical_sample
    tissue_std["Sample_ID"] = tissue_std["Tumor_Sample_Barcode"]
    tissue_std["Timepoint"] = "T0"
    tissue_std["VAF"] = tissue_std.get("VAF_MEASURED")
    # If measured VAF missing, keep as NA (tissue snapshot can still be presence/absence)
    tissue_std["Variant_Key"] = build_variant_key(tissue_std, "Gene", "Protein_Change")

    tissue_std = tissue_std[["Sample_ID", "Assay", "Timepoint", "Gene", "Protein_Change", "VAF", "Variant_Key"]]

    # ---- Standardize liquid table ----
    liquid_std = liquid.copy()
    liquid_std["Assay"] = "liquid"
    liquid_std["Sample_ID"] = liquid_std["Tumor_Sample_Barcode"]
    liquid_std["VAF"] = pd.to_numeric(liquid_std["VAF_LIQUID"], errors="coerce")
    liquid_std["Variant_Key"] = build_variant_key(liquid_std, "Gene", "Protein_Change")

    liquid_std = liquid_std[["Sample_ID", "Assay", "Timepoint", "Gene", "Protein_Change", "VAF", "Origin", "Variant_Key"]]
    liquid_std["origin_artifact_flag"] = (liquid_std["Origin"] == "artifact")

    # Save standardized tables
    tissue_std.to_parquet(OUT / "tissue_variants_std.parquet", index=False)
    liquid_std.to_parquet(OUT / "liquid_variants_std.parquet", index=False)

    # ---- Compute flags on liquid ----
    # Drift: per (Sample_ID, Variant_Key), VAF should increase across timepoints
    tp_order = {"T1": 1, "T2": 2, "T3": 3}
    ltmp = liquid_std.copy()
    ltmp["tp_num"] = ltmp["Timepoint"].map(tp_order).astype("Int64")
    ltmp = ltmp.sort_values(["Sample_ID", "Variant_Key", "tp_num"])

    # aggregate per variant across time
    agg = (
        ltmp.groupby(["Sample_ID", "Variant_Key"], as_index=False)
        .agg(
            gene=("Gene", "first"),
            prot=("Protein_Change", "first"),
            vaf_min=("VAF", "min"),
            vaf_max=("VAF", "max"),
            n_timepoints=("Timepoint", "nunique"),
            first_tp=("tp_num", "min"),
            last_tp=("tp_num", "max"),
        )
    )

    # drift if VAF increases materially and appears in >=2 timepoints
    agg["drift_flag"] = (agg["n_timepoints"] >= 2) & ((agg["vaf_max"] - agg["vaf_min"]) >= 0.01)

    # suspect FP if ultra-low VAF and appears only once
    agg["suspect_fp_flag"] = (agg["n_timepoints"] == 1) & (agg["vaf_max"] <= SUSPECT_VAF_THRESHOLD)

    # late emergent if first appears only at T3 (and wasn't seen earlier)
    agg["late_emergent_flag"] = (agg["first_tp"] == 3)

    # If any row for this variant was tagged as artifact, mark it suspect
    artifact_keys = (
    liquid_std[liquid_std["Origin"] == "artifact"][["Sample_ID", "Variant_Key"]]
    .drop_duplicates()
    .assign(suspect_by_origin=True)
        )

    agg = agg.merge(artifact_keys, on=["Sample_ID", "Variant_Key"], how="left")
    agg["suspect_by_origin"] = agg["suspect_by_origin"].fillna(False)

    # Combine both suspect rules
    agg["suspect_fp_flag"] = agg["suspect_fp_flag"] | agg["suspect_by_origin"]


    # ---- Tissue↔Liquid concordance ----
    tissue_keys = tissue_std[["Sample_ID", "Variant_Key"]].drop_duplicates()
    liquid_keys = liquid_std[["Sample_ID", "Variant_Key"]].drop_duplicates()

    # left join to determine where each key exists
    merged = (
        liquid_keys.merge(tissue_keys.assign(in_tissue=True), on=["Sample_ID", "Variant_Key"], how="left")
        .assign(in_tissue=lambda d: d["in_tissue"].fillna(False))
    )
    # also add liquid presence boolean
    merged["in_liquid"] = True

    # Add tissue-only keys (variants present in tissue, absent in liquid)
    tissue_only = tissue_keys.merge(liquid_keys.assign(in_liquid=True), on=["Sample_ID", "Variant_Key"], how="left")
    tissue_only["in_liquid"] = tissue_only["in_liquid"].fillna(False)
    tissue_only = tissue_only[tissue_only["in_liquid"] == False].copy()
    tissue_only["in_tissue"] = True

    concord = pd.concat([merged, tissue_only[["Sample_ID", "Variant_Key", "in_tissue", "in_liquid"]]], ignore_index=True)

    def concordance_label(row):
        if row["in_tissue"] and row["in_liquid"]:
            return "shared"
        if row["in_tissue"] and (not row["in_liquid"]):
            return "tissue_only"
        if (not row["in_tissue"]) and row["in_liquid"]:
            return "liquid_only"
        return "unknown"

    concord["concordance"] = concord.apply(concordance_label, axis=1)

    # ---- Combine all flags into one table ----
    flags = concord.merge(
        agg[["Sample_ID", "Variant_Key", "gene", "prot", "drift_flag", "suspect_fp_flag", "late_emergent_flag", "vaf_min", "vaf_max", "n_timepoints"]],
        on=["Sample_ID", "Variant_Key"],
        how="left",
    )

    # Fill gene/prot from concordance if missing (e.g., tissue-only variants)
    flags["Gene"] = flags["gene"].fillna(flags["Variant_Key"].str.split("|").str[0])
    flags["Protein_Change"] = flags["prot"].fillna(flags["Variant_Key"].str.split("|").str[1])
    flags.drop(columns=["gene", "prot"], inplace=True)

    # Convenience: “meaningful” liquid-only signal
    flags["meaningful_liquid_flag"] = (flags["concordance"] == "liquid_only") & (flags["vaf_max"].fillna(0) >= MEANINGFUL_VAF_THRESHOLD)

    flags.to_parquet(OUT / "variant_flags.parquet", index=False)

    print("✅ Saved:")
    print(" -", OUT / "tissue_variants_std.parquet")
    print(" -", OUT / "liquid_variants_std.parquet")
    print(" -", OUT / "variant_flags.parquet")
    print("variant_flags shape =", flags.shape)

if __name__ == "__main__":
    main()
