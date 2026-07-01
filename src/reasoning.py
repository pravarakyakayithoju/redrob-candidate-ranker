"""
Generates the required 1-2 sentence reasoning column WITHOUT any model call
(the ranking step can't use one anyway -- no network per submission_spec.md
Section 3). Grounded entirely in fields present in the candidate record, so
it can't hallucinate. Variation comes from: which facts are strongest for
this candidate, and rotating sentence templates by a hash of candidate_id
(deterministic, not random, so reruns are reproducible).
"""
from __future__ import annotations

POSITIVE_TEMPLATES = [
    "{title} with {years:.1f} yrs experience{loc_clause}; {skill_clause}{avail_clause}.",
    "{years:.1f}-year background as {title}{loc_clause}, with {skill_clause}{avail_clause}.",
    "Strong fit: {skill_clause}, currently {title} ({years:.1f} yrs){avail_clause}{loc_clause}.",
]
CONCERN_TEMPLATES = [
    "{title} with {years:.1f} yrs experience; {skill_clause}, but {concern}.",
    "{skill_clause} ({years:.1f} yrs as {title}), though {concern}.",
]


def _skill_clause(feat: dict) -> str:
    bits = []
    if feat["retrieval_hits"] > 0:
        bits.append("hands-on retrieval/embeddings experience")
    if feat["vector_db_hits"] > 0:
        bits.append("vector search infra exposure")
    if feat["ranking_system_hits"] > 0:
        bits.append("has shipped a ranking/search/recommendation system")
    if feat["eval_hits"] > 0:
        bits.append("evaluation-framework experience (NDCG/MRR/A-B testing)")
    if not bits:
        bits.append(f"{feat['n_skills']} listed skills but limited direct retrieval/ranking evidence")
    return ", ".join(bits[:2])


def _loc_clause(feat: dict) -> str:
    if feat["is_preferred_city"]:
        return f", based in {feat['location']} (preferred location)"
    if feat["is_acceptable_city"]:
        return f", based in {feat['location']}"
    if feat["willing_to_relocate"]:
        return f", in {feat['location']} but open to relocation"
    return f", in {feat['location']}, no relocation flagged"


def _avail_clause(feat: dict) -> str:
    if feat["days_inactive"] <= 14 and feat["recruiter_response_rate"] >= 0.5:
        return "; active on-platform with a healthy response rate"
    if feat["days_inactive"] > 120:
        return f"; inactive for {feat['days_inactive']}d, availability uncertain"
    return ""


def generate_reasoning(feat: dict, score_info: dict) -> str:
    idx = int(feat["candidate_id"].split("_")[-1]) % 3
    skill_clause = _skill_clause(feat)
    loc_clause = _loc_clause(feat)
    avail_clause = _avail_clause(feat)

    if score_info["reasons"]:
        concern = score_info["reasons"][0]
        tmpl = CONCERN_TEMPLATES[idx % len(CONCERN_TEMPLATES)]
        return tmpl.format(
            title=feat["current_title"] or "unspecified role",
            years=feat["years_exp"],
            skill_clause=skill_clause,
            concern=concern,
        )

    tmpl = POSITIVE_TEMPLATES[idx % len(POSITIVE_TEMPLATES)]
    return tmpl.format(
        title=feat["current_title"] or "unspecified role",
        years=feat["years_exp"],
        skill_clause=skill_clause,
        loc_clause=loc_clause,
        avail_clause=avail_clause,
    )
