#!/usr/bin/env python3
"""
There's no live leaderboard (submission_spec.md Section 8), so this is your
only real feedback loop. Hand-label a sample of candidates yourself, then
score your ranker against it locally.

How to build labeled_sample.csv:
  1. Pull ~60-100 candidates from candidates.jsonl -- a mix of obvious fits,
     obvious non-fits, and ambiguous/trap cases (title-chasers, keyword
     stuffers, honeypots you've spotted by eye).
  2. For each, read the profile yourself and assign a relevance tier 0-5
     (0 = honeypot/completely wrong, 5 = exactly what the JD wants),
     matching the spirit of submission_spec.md's tier language.
  3. Save as eval/labeled_sample.csv with columns: candidate_id,tier

Usage:
    python eval/evaluate.py --submission submission.csv --labels eval/labeled_sample.csv
"""
import argparse
import math
from pathlib import Path
import pandas as pd


def dcg(relevances: list[float]) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


def ndcg_at_k(ranked_relevances: list[float], k: int) -> float:
    actual = dcg(ranked_relevances[:k])
    ideal = dcg(sorted(ranked_relevances, reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    args = ap.parse_args()

    sub = pd.read_csv(args.submission).sort_values("rank")
    labels = pd.read_csv(args.labels).set_index("candidate_id")["tier"].to_dict()

    ranked_relevances = [labels.get(cid, 0) for cid in sub["candidate_id"]]
    n_labeled_in_top100 = sum(1 for cid in sub["candidate_id"] if cid in labels)

    print(f"Labeled candidates appearing in your top 100: {n_labeled_in_top100}/{len(labels)}")
    print(f"NDCG@10: {ndcg_at_k(ranked_relevances, 10):.4f}")
    print(f"NDCG@50: {ndcg_at_k(ranked_relevances, 50):.4f}")

    relevant = [1 if r >= 3 else 0 for r in ranked_relevances[:10]]
    print(f"P@10 (tier>=3 considered relevant): {sum(relevant)/10:.4f}")

    honeypots_in_top10 = sum(1 for r in ranked_relevances[:10] if r == 0)
    if honeypots_in_top10:
        print(f"WARNING: {honeypots_in_top10} tier-0 (honeypot/bad) candidates in your top 10!")


if __name__ == "__main__":
    main()
