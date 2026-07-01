"""
Encodes the JD's explicit disqualifiers.
HARD gates -> excluded entirely (score = -inf)
SOFT penalties -> multiply down the score
"""
from __future__ import annotations

HARD_GATE_PENALTY = float("-inf")


def evaluate(feat: dict) -> tuple[float, list[str]]:
    reasons = []

    if feat["pure_research_career"]:
        return HARD_GATE_PENALTY, ["entire career in pure research/academic roles, no production deployment (JD hard gate)"]

    if feat["all_consulting_career"]:
        return HARD_GATE_PENALTY, ["entire career at services/consulting firms with no product-company experience (JD hard gate)"]

    penalty = 1.0

    if feat["langchain_only_recent"]:
        penalty *= 0.15
        reasons.append("AI experience appears limited to <12mo of LangChain/OpenAI-wrapper work with no pre-LLM production ML")

    if feat["senior_no_code_flag"]:
        penalty *= 0.35
        reasons.append("current title suggests 18+ months without hands-on production coding (Architect/Director/Manager track)")

    if feat["title_chaser_flag"]:
        penalty *= 0.5
        reasons.append("career pattern shows short tenures (<18mo avg) with rapid seniority-title escalation across companies")

    if feat["cv_only_flag"]:
        penalty *= 0.3
        reasons.append("background centers on computer vision/speech/robotics with no NLP/IR exposure")

    if feat.get("keyword_stuffer_flag"):
        penalty *= 0.05
        reasons.append(feat.get("keyword_stuffer_detail", "keyword-stuffer pattern"))

    if feat["closed_source_flag"]:
        penalty *= 0.85
        reasons.append("5+ yrs experience with no visible external validation (GitHub activity, OSS)")

    return penalty, reasons
