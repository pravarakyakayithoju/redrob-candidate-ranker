# Redrob Hackathon — Intelligent Candidate Ranker

A ranking system that reads the JD's actual meaning (including its explicit
disqualifiers and "read between the lines" ideal profile), not just its
keywords, and produces a defensible top-100 shortlist with grounded reasoning.

## How it works (2-phase, per the compute constraints)

```
precompute.py   (unbounded time, run once per candidates.jsonl)
    ├─ parses every candidate
    ├─ extracts ~30 engineered features per candidate (skills evidence,
    │  career-history keyword hits, disqualifier flags, honeypot flags)
    └─ encodes each candidate's profile+career text with a local,
       CPU-only sentence embedding model (BAAI/bge-small-en-v1.5)
    → cache/features.parquet, cache/embeddings.npy, cache/honeypots.json

rank.py         (<=5min, <=16GB RAM, CPU-only, NO network — the reproduced step)
    ├─ loads the cache (no re-parsing, no re-embedding of 100K rows)
    ├─ embeds the JD's ideal-profile text once (same local model)
    ├─ vectorized cosine similarity against all cached embeddings
    ├─ hybrid score = disqualifier_penalty * weighted(semantic, skill_fit,
    │  experience_fit, location_fit, nice_to_haves) * availability_modifier
    ├─ excludes honeypots and hard-gated candidates entirely
    ├─ takes top 100, generates grounded template-based reasoning
    └─ writes submission.csv
```

No LLM API is called anywhere. Reasoning is generated from actual candidate
fields via templates, not a model — required by the no-network ranking
constraint anyway.

## Why this architecture

- **Semantic similarity alone is gameable** by keyword-stuffed profiles (the
  JD explicitly warns about this) — so it's one of five weighted components,
  not the whole score.
- **Rule-based disqualifiers are the JD's own words**, encoded directly
  (`src/disqualifiers.py`, `src/constants.py`) — pure-research-only career
  and all-consulting-firm career are hard gates; title-chasing, CV/speech-only
  background, and LangChain-tutorial-only "AI experience" are soft penalties,
  matching the JD's own "probably not" vs "will not" language.
- **Honeypots are excluded before scoring**, not down-weighted, because the
  spec disqualifies submissions with >10% honeypot rate in the top 100 —
  not worth the risk (`src/honeypot.py`).
- **Redrob behavioral signals modify, not replace**, the fit score — a
  perfect-on-paper candidate who's gone quiet for months is down-weighted,
  per the JD's explicit instruction.

## Setup

```bash
pip install -r requirements.txt

# One-time, needs internet, downloads+caches the embedding model locally:
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
```

After that, everything runs fully offline.

## Reproduce the submission

```bash
python precompute.py --candidates data/candidates.jsonl --out-dir cache/
python rank.py --candidates data/candidates.jsonl --cache-dir cache/ \
               --jd data/jd_ideal_profile.txt --out submission.csv
python validate_submission.py submission.csv
```

`rank.py` alone is what gets reproduced under the compute constraints; it
prints its own wall-clock time on completion.

## Validating your approach (no live leaderboard)

Since scores aren't revealed during the competition, hand-label a validation
sample and check yourself:

```bash
# 1. Fill in eval/labeled_sample.csv (candidate_id,tier 0-5) by reading ~60-100
#    profiles yourself against the JD.
# 2. python eval/evaluate.py --submission submission.csv --labels eval/labeled_sample.csv
```

Re-tune weights in `src/scoring.py` against this, not against the hidden set.

## Repo layout

```
precompute.py, rank.py        entry points
src/
  constants.py                 every rule traceable to a JD sentence
  features.py                  raw candidate -> feature dict
  honeypot.py                  impossible-profile detector
  disqualifiers.py              hard gates + soft penalties from the JD
  embeddings.py                local embedding model (+ offline fallback)
  scoring.py                    hybrid scorer, weights documented inline
  reasoning.py                  template-based, fact-grounded NLG
eval/                          offline validation harness
tests/                         unit tests for honeypot + disqualifier logic
sandbox/app.py                 minimal Streamlit demo for the sandbox-link requirement
data/jd_ideal_profile.txt      extracted JD "ideal candidate" text, used as embedding target
```

## Known limitations

- Disqualifier rules are keyword/heuristic-based on `career_history`
  descriptions, not a learned classifier — false positives/negatives are
  possible on unusually-worded profiles. Documented per-rule in
  `src/disqualifiers.py` and `src/constants.py`.
- The "closed-source only, no external validation" JD disqualifier is
  approximated via `github_activity_score` alone, since the dataset has no
  publication/talk field — acknowledged as a soft, imperfect proxy.
- Weights in `src/scoring.py` are a documented first pass, tuned against a
  small hand-labeled sample, not a learned/optimized ranker — a valid
  follow-up would be to fit weights via a learning-to-rank model once enough
  labeled data exists.

## AI tool usage

Declared honestly in `submission_metadata.yaml`. Architecture, rule design,
and weighting decisions were reasoned through interactively; all code was
reviewed, tested, and run locally before submission.
