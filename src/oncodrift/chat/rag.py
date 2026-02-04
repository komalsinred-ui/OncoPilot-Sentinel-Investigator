from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[3]
INDEX_PATH = ROOT / "data" / "processed" / "kb_index.parquet"


def _matches_doc_filter(source_path: str, doc_filter: list[str]) -> bool:
    if not source_path:
        return False

    sp = str(source_path).replace("\\", "/").lower()
    base = Path(source_path).name.lower()

    wanted_full = {(d or "").replace("\\", "/").lower() for d in doc_filter}
    wanted_base = {Path(d).name.lower() for d in doc_filter}

    return (sp in wanted_full) or (base in wanted_base)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return b @ a


def retrieve_knowledge(query: str, top_k: int = 5, doc_filter: list[str] | None = None) -> dict:
    """
    Returns top_k KB chunks as:
    [{chunk_id, doc_id, text, score, source_path}]
    """

    if not INDEX_PATH.exists():
        return {
            "found": False,
            "chunks": [],
            "note": "KB index not found. Run scripts/05_build_kb_index.py first.",
        }

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {
            "found": False,
            "chunks": [],
            "note": "Missing OPENAI_API_KEY env var.",
        }

    idx = pd.read_parquet(INDEX_PATH)

    # ✅ FIX: apply doc_filter correctly
    if doc_filter:
        doc_filter = [str(d) for d in doc_filter if d]
        idx = idx[
            idx["source_path"].apply(
                lambda sp: _matches_doc_filter(sp, doc_filter)
            )
        ]

    # ✅ FIX: check AFTER filtering
    if len(idx) == 0:
        return {
            "found": False,
            "chunks": [],
            "note": "KB filter returned no documents.",
        }

    client = OpenAI(api_key=api_key)

    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=query,
    ).data[0].embedding

    q = np.array(emb, dtype=np.float32)

    mat = np.vstack(
        idx["embedding"].apply(lambda x: np.array(x, dtype=np.float32)).tolist()
    )

    sims = _cosine_sim(q, mat)

    idx = idx.copy()
    idx["score"] = sims

    top = idx.sort_values("score", ascending=False).head(int(top_k))

    chunks = top[
        ["chunk_id", "doc_id", "text", "score", "source_path"]
    ].to_dict(orient="records")

    return {
        "found": True,
        "chunks": chunks,
        "source": "kb_index.parquet",
    }
