from __future__ import annotations

import os
from pathlib import Path
import re
import numpy as np
import pandas as pd
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]          # repo root (as you intended)
KB_DIR = ROOT / "data" / "kb"
OUT = ROOT / "data" / "processed" / "kb_index.parquet"
OUT.parent.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 700        # characters
CHUNK_OVERLAP = 120     # characters


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    chunks: list[str] = []
    i = 0
    n = len(text)

    while i < n:
        j = min(n, i + chunk_size)
        chunks.append(text[i:j].strip())

        if j == n:
            break

        # ✅ correct overlap
        i = max(0, j - overlap)

    return [c for c in chunks if c]


def embed_texts(client: OpenAI, texts: list[str], model: str = "text-embedding-3-small") -> np.ndarray:
    resp = client.embeddings.create(model=model, input=texts)
    vectors = [r.embedding for r in resp.data]
    return np.array(vectors, dtype=np.float32)


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY env var.")

    if not KB_DIR.exists():
        raise RuntimeError(f"KB_DIR not found: {KB_DIR}")

    client = OpenAI(api_key=api_key)

    rows = []

    for path in sorted(KB_DIR.glob("*.md")):
        doc_id = path.stem
        text = path.read_text(encoding="utf-8")
        chunks = chunk_text(text)

        if not chunks:
            print(f"Skipping empty doc: {path.name}")
            continue

        vecs = embed_texts(client, chunks)

        for idx, (chunk, vec) in enumerate(zip(chunks, vecs)):
            rows.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": f"{doc_id}::{idx}",
                    "text": chunk,
                    "embedding": vec.tolist(),
                    "source_path": str(path.relative_to(ROOT)).replace("\\", "/"),  # ✅ normalize
                }
            )

        print(f"Embedded {doc_id}: chunks={len(chunks)}")

    df = pd.DataFrame(rows)

    if len(df) == 0:
        raise RuntimeError("No KB rows produced. Check KB_DIR contents (*.md).")

    df.to_parquet(OUT, index=False)
    print("✅ Saved KB index:", OUT, "rows=", len(df))


if __name__ == "__main__":
    main()
