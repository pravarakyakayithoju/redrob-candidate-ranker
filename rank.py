#!/usr/bin/env python3
"""
Phase 2: rank. This is the script that gets reproduced in the sandboxed
Docker container: <=5min wall-clock, <=16GB RAM, CPU only, NO network calls.
It only reads the precomputed cache -- it never touches the network and
never loads an LLM. The embedding model used here is loaded from local
cache (already downloaded during precompute / image build), so no download
happens at ranking time either.

Usage:
    python rank.py --candidates data/candidates.jsonl --cache-dir cache/ \
                    --jd data/jd_ideal_profile.txt --out submission.csv
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent))
from src.embeddings import LocalEmbedder, DEFAULT_MODEL
from src.scoring import score_candidate
from src.reasoning import generate_reasoning

TOP_N = 100


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, type=Path, help="only used to validate candidate_id existence")
    ap.add_argument("--cache-dir", default=Path("cache"), type=Path)
    ap.add_argument("--jd", default=Path("data/jd_ideal_profile.txt"), type=Path)
    ap.add_argument("--out", default=Path("submission.csv"), type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    print("[rank] loading cache ...")
    df = pd.read_parquet(args.cache_dir / "features.parquet")
    embeddings = np.load(args.cache_dir / "embeddings.npy")
    assert len(df) == embeddings.shape[0], "features/embeddings row mismatch -- rerun precompute.py"

    print("[rank] embedding JD ideal-profile text (local model, no network) ...")
    embedder = LocalEmbedder(args.model, fallback_state_path=args.cache_dir / "fallback_embedder.pkl")
    jd_text = args.jd.read_text()
    jd_vec = embedder.encode([jd_text])[0]  # already normalized

    # cosine similarity: embeddings are already normalized, so a dot product suffices
    sims = embeddings @ jd_vec

    print(f"[rank] scoring {len(df)} candidates ...")
    results = []
    for i, row in enumerate(df.itertuples(index=False)):
        feat = row._asdict()
        feat["skill_names"] = feat["skill_names"].split("|") if feat["skill_names"] else []
        if feat.get("is_honeypot"):
            continue  # hard-excluded, never enters the top 100
        info = score_candidate(feat, float(sims[i]))
        if info["hard_gated"]:
            continue
        results.append((feat, info))

    results.sort(key=lambda t: (-round(t[1]["score"], 4), t[0]["candidate_id"]))
    top = results[:TOP_N]

    print(f"[rank] generating reasoning for top {len(top)} ...")
    out_rows = []
    for rank, (feat, info) in enumerate(top, start=1):
        out_rows.append({
            "candidate_id": feat["candidate_id"],
            "rank": rank,
            "score": round(float(info["score"]), 4),
            "reasoning": generate_reasoning(feat, info),
        })

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(args.out, index=False)
    elapsed = time.time() - t0
    print(f"[rank] wrote {args.out} -- {len(out_df)} rows in {elapsed:.1f}s "
          f"({'OK' if elapsed <= 300 else 'OVER 5-MIN BUDGET, INVESTIGATE'})")


if __name__ == "__main__":
    main()
