#!/usr/bin/env python3
"""
Phase 1: precompute. Not subject to the 5-minute ranking budget (spec 3:
"pre-computation may exceed the 5-minute window, but the ranking step... must
complete within it"). Run this once whenever candidates.jsonl changes.

Usage:
    python precompute.py --candidates data/candidates.jsonl --out-dir cache/

Produces:
    cache/features.parquet   -- one row per candidate, engineered features
    cache/embeddings.npy     -- float32 [N, D] local embeddings, row-aligned with parquet
    cache/honeypots.json     -- candidate_id -> reasons, for candidates flagged as honeypots
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from src.features import extract_features, embedding_text
from src.honeypot import check_honeypot
from src.embeddings import LocalEmbedder, DEFAULT_MODEL


def iter_candidates(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, type=Path)
    ap.add_argument("--out-dir", default=Path("cache"), type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[precompute] reading {args.candidates} ...")
    rows, texts, honeypots = [], [], {}

    for cand in iter_candidates(args.candidates):
        feat = extract_features(cand)
        is_hp, reasons = check_honeypot(cand)
        feat["is_honeypot"] = is_hp
        if is_hp:
            honeypots[cand["candidate_id"]] = reasons
        rows.append(feat)
        texts.append(embedding_text(cand))

    print(f"[precompute] parsed {len(rows)} candidates in {time.time()-t0:.1f}s "
          f"({len(honeypots)} flagged as honeypots)")

    df = pd.DataFrame(rows)
    # skill_names is a list -> not parquet-friendly as-is, store as pipe-joined string
    df["skill_names"] = df["skill_names"].apply(lambda xs: "|".join(xs))

    t1 = time.time()
    print(f"[precompute] loading embedding model {args.model} ...")
    embedder = LocalEmbedder(args.model, fallback_state_path=args.out_dir / "fallback_embedder.pkl")
    print(f"[precompute] encoding {len(texts)} candidate profiles ...")
    embeddings = embedder.encode(texts, batch_size=args.batch_size)
    print(f"[precompute] embedding done in {time.time()-t1:.1f}s, shape={embeddings.shape}")

    df.to_parquet(args.out_dir / "features.parquet", index=False)
    np.save(args.out_dir / "embeddings.npy", embeddings.astype(np.float32))
    with open(args.out_dir / "honeypots.json", "w") as f:
        json.dump(honeypots, f, indent=2)
    with open(args.out_dir / "meta.json", "w") as f:
        json.dump({"model": args.model, "n_candidates": len(rows), "embedding_dim": int(embeddings.shape[1])}, f, indent=2)

    print(f"[precompute] wrote cache to {args.out_dir}/  total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
