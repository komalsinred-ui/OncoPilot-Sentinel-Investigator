import pandas as pd
from pathlib import Path

ROOT = Path(".").resolve()
PROCESSED = ROOT / "data" / "processed"

flags = pd.read_parquet(PROCESSED / "variant_flags.parquet")

print("Total rows:", len(flags))
print("Columns:", list(flags.columns))

# Normalize gene column just in case
flags["Gene_norm"] = flags["Gene"].astype(str).str.upper()

# Check ESR1 presence
esr1 = flags[flags["Gene_norm"] == "ESR1"]
print("\nESR1 rows:", len(esr1))

# Check late emergent column existence
if "late_emergent_flag" in flags.columns:
    print("late_emergent_flag dtype:", flags["late_emergent_flag"].dtype)

    late_esr1 = esr1[esr1["late_emergent_flag"] == True]
    print("ESR1 + late_emergent_flag=True rows:", len(late_esr1))

    # Show a few rows if they exist
    if len(late_esr1) > 0:
        display_cols = [
            c for c in [
                "Sample_ID","Variant_Key","Gene","Protein_Change",
                "concordance","late_emergent_flag","suspect_fp_flag",
                "vaf_min","vaf_max","n_timepoints"
            ] if c in late_esr1.columns
        ]
        print(late_esr1[display_cols].head(10))
else:
    print("❌ late_emergent_flag column NOT FOUND")
