"""
Minimal sandbox demo for the required "sandbox / demo link" (submission_spec.md
Section 10.5). Runs the SAME src/ logic as rank.py, on a small uploaded sample.
Deploy as-is to Streamlit Community Cloud / HuggingFace Spaces.

Run locally:  streamlit run sandbox/app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.features import extract_features, embedding_text
from src.honeypot import check_honeypot
from src.embeddings import LocalEmbedder, DEFAULT_MODEL
from src.scoring import score_candidate
from src.reasoning import generate_reasoning

st.set_page_config(page_title="Redrob Candidate Ranker -- Sandbox", layout="wide")
st.title("Redrob Candidate Ranker -- Sandbox Demo")
st.caption(
    "Runs the exact same scoring logic as rank.py, on a small uploaded sample "
    "(≤100 candidates). Not the full 100K pipeline -- see the GitHub repo for that."
)

DEFAULT_JD_PATH = Path(__file__).parent.parent / "data" / "jd_ideal_profile.txt"

uploaded = st.file_uploader("Upload a small candidates.jsonl sample", type=["jsonl", "json"])
jd_text = st.text_area("JD ideal-profile text", value=DEFAULT_JD_PATH.read_text() if DEFAULT_JD_PATH.exists() else "")

if uploaded and st.button("Rank candidates"):
    raw = uploaded.read().decode("utf-8")
    if uploaded.name.endswith(".json"):
        candidates = json.loads(raw)
    else:
        candidates = [json.loads(l) for l in raw.splitlines() if l.strip()]

    with st.spinner("Loading local embedding model (cached, no network at rank time)..."):
        embedder = LocalEmbedder(DEFAULT_MODEL, fallback_state_path=Path("sandbox_fallback.pkl"))

    rows, texts, honeypot_flags = [], [], {}
    for cand in candidates:
        feat = extract_features(cand)
        is_hp, reasons = check_honeypot(cand)
        feat["is_honeypot"] = is_hp
        if is_hp:
            honeypot_flags[cand["candidate_id"]] = reasons
        rows.append(feat)
        texts.append(embedding_text(cand))

    embeddings = embedder.encode(texts)
    jd_vec = embedder.encode([jd_text])[0]
    sims = embeddings @ jd_vec

    results = []
    for i, feat in enumerate(rows):
        if feat["is_honeypot"]:
            continue
        info = score_candidate(feat, float(sims[i]))
        if info["hard_gated"]:
            continue
        results.append((feat, info))
    results.sort(key=lambda t: (-t[1]["score"], t[0]["candidate_id"]))

    out_rows = [
        {
            "rank": r + 1,
            "candidate_id": feat["candidate_id"],
            "score": round(float(info["score"]), 4),
            "reasoning": generate_reasoning(feat, info),
        }
        for r, (feat, info) in enumerate(results)
    ]

    st.success(f"Ranked {len(out_rows)} eligible candidates ({len(honeypot_flags)} honeypots excluded).")
    st.dataframe(pd.DataFrame(out_rows), use_container_width=True)

    if honeypot_flags:
        with st.expander(f"Excluded honeypots ({len(honeypot_flags)})"):
            for cid, reasons in honeypot_flags.items():
                st.write(f"**{cid}**: {reasons}")
