# OncoPilot — Sentinel → Investigator Handshake (Deterministic)

OncoPilot is an explainable oncology intelligence prototype that detects late-emergent, drifting, and suspect genomic variants and converts cohort-level alerts into prioritized, variant-level investigation packs.

## What it does
- Sentinel: cohort-wide rule-based alerts (late-emergent, drift, suspect FP, etc.)
- Investigator: converts alerts into investigation packs (flags + swarm + timeline + clinical context)
- Streamlit UI: review packs, severity calibration, export final run report JSON

## What it does NOT do
- Not a clinical decision system
- Requires human review
- Uses de-identified / research-safe assumptions

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run apps/7_investigator_sentinel_handshake.py
