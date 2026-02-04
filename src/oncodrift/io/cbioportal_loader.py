from __future__ import annotations

from pathlib import Path
import pandas as pd

CBIO_COMMENT_PREFIX = "#"

def read_cbio_tsv(path: str | Path) -> pd.DataFrame:
    """
    cBioPortal .txt files are typically TAB-separated with comment lines starting with '#'.
    This loader:
      - skips comment lines
      - reads as TSV
      - keeps strings as strings (avoid accidental numeric coercion on IDs)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    # cBioPortal files may have comment headers
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    # find the first non-comment line = header
    header_idx = None
    for i, line in enumerate(lines):
        if not line.startswith(CBIO_COMMENT_PREFIX) and line.strip():
            header_idx = i
            break

    if header_idx is None:
        raise ValueError(f"No header/data found in {path}")

    # Load with pandas from the raw file, skipping comment rows
    df = pd.read_csv(
        path,
        sep="\t",
        comment=CBIO_COMMENT_PREFIX,
        dtype=str,
        low_memory=False,
    )
    # strip whitespace in column names
    df.columns = [c.strip() for c in df.columns]
    return df
