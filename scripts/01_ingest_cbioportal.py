from pathlib import Path
import pandas as pd
import numpy as np

from oncodrift.io.cbioportal_loader import read_cbio_tsv

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "mutations": "data_mutations.txt",
    "cna": "data_cna.txt",
    "clinical_patient": "data_clinical_patient.txt",
    "clinical_sample": "data_clinical_sample.txt",
}

def add_vaf_fields(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds:
    - VAF_MEASURED: computed from counts when available
    - VAF_BASELINE: synthetic baseline used only for temporal simulation
    """

    # Measured VAF (often missing in METABRIC)
    if {"t_alt_count", "t_ref_count"}.issubset(df.columns):
        alt = pd.to_numeric(df["t_alt_count"], errors="coerce")
        ref = pd.to_numeric(df["t_ref_count"], errors="coerce")
        denom = alt + ref
        df["VAF_MEASURED"] = alt / denom
    else:
        df["VAF_MEASURED"] = pd.NA

    # Synthetic baseline for simulation ONLY
    rng = np.random.default_rng(42)
    df["VAF_BASELINE"] = rng.beta(1.2, 12.0, size=len(df))

    return df
'''older function**
def add_vaf_if_possible(df: pd.DataFrame) -> pd.DataFrame:
    """Add VAF column if tumor ref/alt counts exist."""
    if {"t_alt_count", "t_ref_count"}.issubset(df.columns):
        alt = pd.to_numeric(df["t_alt_count"], errors="coerce")
        ref = pd.to_numeric(df["t_ref_count"], errors="coerce")
        denom = alt + ref
        df["VAF"] = alt / denom
    else:
        df["VAF"] = pd.NA
    
    # If VAF is mostly missing, create a proxy for demo/simulation (clearly labeled)
    if "VAF" in df.columns:
        missing_ratio = df["VAF"].isna().mean()
        if missing_ratio > 0.95:
        # Proxy ranges: very small to moderate; skew low like ctDNA scenarios
            rng = np.random.default_rng(42)
            df["VAF_PROXY"] = rng.beta(1.2, 12.0, size=len(df))  # mostly low values
        else:
            df["VAF_PROXY"] = df["VAF"]
    else:
        df["VAF_PROXY"] = pd.NA
    
    return df
'''
def main():
    for key, fname in FILES.items():
        path = RAW / fname
        df = read_cbio_tsv(path)

        # Add VAF only for mutations (won't hurt others, but clean to apply here)
        if key == "mutations":
            df = add_vaf_fields(df)

        print(f"{key}: shape={df.shape} cols={len(df.columns)}")
        df.to_parquet(OUT / f"{key}.parquet", index=False)

    print("\n✅ Saved parquet files to:", OUT)

if __name__ == "__main__":
    main()
