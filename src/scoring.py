"""
final_score = disqualifier_penalty
              * (W_SEM*semantic + W_SKILL*skill_fit + W_EXP*experience_fit + W_LOC*location_fit)
              * availability_modifier

Every weight below is a judgment call -- document your reasoning for these
in the deck, and re-tune against your own hand-labeled validation set
(see eval/). These starting values are a defensible first pass, not gospel.
"""
from __future__ import annotations
import math
from . import disqualifiers as DQ

WEIGHTS = {
    "semantic": 0.35,
    "skill_fit": 0.30,
    "experience_fit": 0.15,
    "location_fit": 0.10,
    "nice_to_have": 0.10,
}


def _gaussian(x: float, center: float, width: float) -> float:
    return math.exp(-((x - center) ** 2) / (2 * width ** 2))


def experience_fit(feat: dict) -> float:
    # JD: "5-9 years... ideal candidate roughly 6-8 years"
    return _gaussian(feat["years_exp"], center=7.0, width=3.0)


def skill_fit(feat: dict) -> float:
    # "Things you absolutely need" -- these four are the core bar
    core = (
        min(feat["retrieval_hits"], 3) / 3 * 0.30
        + min(feat["vector_db_hits"], 3) / 3 * 0.25
        + feat["python_strength"] * 0.20
        + min(feat["eval_hits"], 2) / 2 * 0.15
        + min(feat["ranking_system_hits"], 2) / 2 * 0.10
    )
    return min(core, 1.0)


def nice_to_have_bonus(feat: dict) -> float:
    bonus = (
        min(feat["finetune_hits"], 2) / 2 * 0.25
        + min(feat["ltr_hits"], 2) / 2 * 0.25
        + min(feat["hrtech_hits"], 2) / 2 * 0.25
        + feat["opensource_signal"] * 0.25
    )
    return min(bonus, 1.0)


def location_fit(feat: dict) -> float:
    if feat["is_preferred_city"]:
        return 1.0
    if feat["is_acceptable_city"]:
        return 0.75
    if feat["willing_to_relocate"]:
        return 0.45
    return 0.15


def availability_modifier(feat: dict) -> float:
    """
    JD: 'a perfect-on-paper candidate who hasn't logged in for 6 months and
    has a 5% recruiter response rate is, for hiring purposes, not actually
    available. Down-weight them appropriately.'
    Multiplicative, bounded to [0.3, 1.15] so it nudges rather than dominates.
    """
    recency = 1.0 if feat["days_inactive"] <= 14 else (0.85 if feat["days_inactive"] <= 45 else (0.6 if feat["days_inactive"] <= 120 else 0.35))
    response = 0.5 + 0.5 * feat["recruiter_response_rate"]
    openness = 1.05 if feat["open_to_work_flag"] else 0.85
    notice = 1.05 if feat["notice_period_days"] <= 30 else (1.0 if feat["notice_period_days"] <= 60 else 0.9)
    raw = recency * response * openness * notice
    return max(0.3, min(raw, 1.15))


def score_candidate(feat: dict, semantic_sim: float) -> dict:
    """semantic_sim: cosine similarity in [-1, 1] between candidate and JD ideal-profile embedding."""
    dq_penalty, dq_reasons = DQ.evaluate(feat)
    if dq_penalty == DQ.HARD_GATE_PENALTY:
        return {"score": float("-inf"), "reasons": dq_reasons, "hard_gated": True}

    sem_norm = max(0.0, (semantic_sim + 1) / 2)  # map [-1,1] -> [0,1]
    base = (
        WEIGHTS["semantic"] * sem_norm
        + WEIGHTS["skill_fit"] * skill_fit(feat)
        + WEIGHTS["experience_fit"] * experience_fit(feat)
        + WEIGHTS["location_fit"] * location_fit(feat)
        + WEIGHTS["nice_to_have"] * nice_to_have_bonus(feat)
    )
    avail = availability_modifier(feat)
    final = base * dq_penalty * avail

    return {
        "score": final,
        "hard_gated": False,
        "semantic": sem_norm,
        "skill_fit": skill_fit(feat),
        "experience_fit": experience_fit(feat),
        "location_fit": location_fit(feat),
        "nice_to_have": nice_to_have_bonus(feat),
        "dq_penalty": dq_penalty,
        "availability": avail,
        "reasons": dq_reasons,
    }
