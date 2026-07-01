"""
Turn a raw candidate record into a flat feature dict + a text blob for embedding.
"""
from __future__ import annotations
import datetime as dt
from . import constants as C


def _lower_join(*parts) -> str:
    return " ".join(str(p) for p in parts if p).lower()


def _career_text_blob(cand: dict) -> str:
    bits = [cand["profile"].get("headline", ""), cand["profile"].get("summary", "")]
    for role in cand.get("career_history", []):
        bits.append(role.get("title", ""))
        bits.append(role.get("description", ""))
    return _lower_join(*bits)


def _skill_names_lower(cand: dict) -> set:
    return {s["name"].lower() for s in cand.get("skills", [])}


def _keyword_hits(text: str, keywords: set) -> int:
    return sum(1 for kw in keywords if kw in text)


def embedding_text(cand: dict) -> str:
    p = cand["profile"]
    parts = [p.get("headline", ""), p.get("summary", "")]
    for role in cand.get("career_history", []):
        parts.append(f"{role.get('title','')} at {role.get('company','')}: {role.get('description','')}")
    return "\n".join(parts)


def extract_features(cand: dict) -> dict:
    profile = cand["profile"]
    history = cand.get("career_history", [])
    signals = cand.get("redrob_signals", {})
    skills = cand.get("skills", [])

    text_blob = _career_text_blob(cand)
    skill_names = _skill_names_lower(cand)

    years_exp = profile.get("years_of_experience", 0) or 0
    total_history_months = sum(r.get("duration_months", 0) or 0 for r in history)

    location = (profile.get("location") or "").lower()
    is_preferred_city = any(c in location for c in C.PREFERRED_CITIES)
    is_acceptable_city = any(c in location for c in C.ACCEPTABLE_CITIES)

    retrieval_hits = _keyword_hits(text_blob, C.RETRIEVAL_KEYWORDS) + _keyword_hits(
        " ".join(skill_names), C.RETRIEVAL_KEYWORDS
    )
    vector_db_hits = _keyword_hits(text_blob, C.VECTOR_DB_KEYWORDS) + _keyword_hits(
        " ".join(skill_names), C.VECTOR_DB_KEYWORDS
    )
    eval_hits = _keyword_hits(text_blob, C.EVAL_FRAMEWORK_KEYWORDS)
    ranking_system_hits = _keyword_hits(text_blob, C.RANKING_SYSTEM_KEYWORDS)
    production_scale_hits = _keyword_hits(text_blob, C.PRODUCTION_SCALE_KEYWORDS)
    python_skill = next((s for s in skills if s["name"].lower() == "python"), None)
    python_strength = 0.0
    if python_skill:
        prof_map = {"beginner": 0.25, "intermediate": 0.5, "advanced": 0.8, "expert": 1.0}
        python_strength = prof_map.get(python_skill.get("proficiency"), 0.5)

    finetune_hits = _keyword_hits(text_blob, C.FINE_TUNE_KEYWORDS)
    ltr_hits = _keyword_hits(text_blob, C.LEARNING_TO_RANK_KEYWORDS)
    hrtech_hits = _keyword_hits(text_blob, C.HR_TECH_KEYWORDS)
    distributed_hits = _keyword_hits(text_blob, C.DISTRIBUTED_KEYWORDS)
    opensource_signal = 1 if (cand.get("redrob_signals", {}).get("github_activity_score", -1) or -1) > 20 else 0

    cv_speech_hits = _keyword_hits(text_blob, C.CV_SPEECH_ROBOTICS_KEYWORDS)
    nlp_ir_hits = _keyword_hits(text_blob, C.NLP_IR_KEYWORDS)

    all_companies = {r.get("company", "").lower() for r in history} | {(profile.get("current_company") or "").lower()}
    all_consulting = len(all_companies) > 0 and all(
        any(cf in comp for cf in C.CONSULTING_FIRMS) for comp in all_companies if comp
    )

    all_titles = {r.get("title", "").lower() for r in history} | {(profile.get("current_title") or "").lower()}
    pure_research = bool(all_titles) and all(
        any(rt in t for rt in C.RESEARCH_ONLY_TITLES) for t in all_titles
    ) and not any("engineer" in t or "developer" in t for t in all_titles)

    langchain_hits = _keyword_hits(text_blob, C.LANGCHAIN_TUTORIAL_KEYWORDS)
    pre_llm_signal = _keyword_hits(text_blob, C.PRE_LLM_ML_KEYWORDS)
    ai_role_months = 0
    earliest_ai_year = None
    for r in history:
        rtext = _lower_join(r.get("title", ""), r.get("description", ""))
        if _keyword_hits(rtext, C.RETRIEVAL_KEYWORDS | C.LANGCHAIN_TUTORIAL_KEYWORDS | C.PRE_LLM_ML_KEYWORDS) > 0:
            ai_role_months += r.get("duration_months", 0) or 0
            try:
                yr = int((r.get("start_date") or "9999")[:4])
                earliest_ai_year = yr if earliest_ai_year is None else min(earliest_ai_year, yr)
            except ValueError:
                pass
    langchain_only_recent = (
        langchain_hits > 0
        and pre_llm_signal == 0
        and ai_role_months <= 12
        and (earliest_ai_year is None or earliest_ai_year >= 2023)
    )

    current_title_l = (profile.get("current_title") or "").lower()
    current_is_noncoding_senior = any(t in current_title_l for t in C.NON_CODING_SENIOR_TITLES)
    current_role = next((r for r in history if r.get("is_current")), None)
    current_role_months = current_role.get("duration_months", 0) if current_role else 0
    senior_no_code_flag = current_is_noncoding_senior and current_role_months >= 18

    seniority_words = ["senior", "staff", "principal", "lead"]
    seniority_jumps = sum(
        1 for r in history if any(w in (r.get("title") or "").lower() for w in seniority_words)
    )
    avg_tenure_months = (total_history_months / len(history)) if history else 0
    title_chaser_flag = len(history) >= 3 and avg_tenure_months < 18 and seniority_jumps >= 2

    github_score = signals.get("github_activity_score", -1)
    closed_source_flag = years_exp >= 5 and (github_score is None or github_score <= 0)

    cv_only_flag = cv_speech_hits >= 2 and nlp_ir_hits == 0

    ai_keyword_skill_count = sum(1 for kw in C.TIER5_KEYWORD_SKILLS if kw in skill_names)
    is_nontech_title = any(m in current_title_l for m in C.NON_TECHNICAL_TITLE_MARKERS)
    stuffer_corroborated = any(
        any(kw in (r.get("description") or "").lower() for kw in C.RETRIEVAL_KEYWORDS | C.NLP_IR_KEYWORDS)
        for r in history
    )
    keyword_stuffer_flag = ai_keyword_skill_count >= 5 and is_nontech_title and not stuffer_corroborated
    keyword_stuffer_detail = f"{ai_keyword_skill_count} AI keyword skills listed but title is non-technical, no corroborating work history"

    last_active = signals.get("last_active_date")
    days_inactive = None
    if last_active:
        try:
            days_inactive = (dt.date.today() - dt.date.fromisoformat(last_active)).days
        except ValueError:
            pass

    return {
        "candidate_id": cand["candidate_id"],
        "years_exp": years_exp,
        "total_history_months": total_history_months,
        "current_title": profile.get("current_title", ""),
        "current_company": profile.get("current_company", ""),
        "location": profile.get("location", ""),
        "is_preferred_city": is_preferred_city,
        "is_acceptable_city": is_acceptable_city,
        "willing_to_relocate": bool(signals.get("willing_to_relocate", False)),
        "retrieval_hits": retrieval_hits,
        "vector_db_hits": vector_db_hits,
        "eval_hits": eval_hits,
        "ranking_system_hits": ranking_system_hits,
        "production_scale_hits": production_scale_hits,
        "python_strength": python_strength,
        "finetune_hits": finetune_hits,
        "ltr_hits": ltr_hits,
        "hrtech_hits": hrtech_hits,
        "distributed_hits": distributed_hits,
        "opensource_signal": opensource_signal,
        "all_consulting_career": all_consulting,
        "pure_research_career": pure_research,
        "langchain_only_recent": langchain_only_recent,
        "senior_no_code_flag": senior_no_code_flag,
        "title_chaser_flag": title_chaser_flag,
        "closed_source_flag": closed_source_flag,
        "cv_only_flag": cv_only_flag,
        "keyword_stuffer_flag": keyword_stuffer_flag,
        "keyword_stuffer_detail": keyword_stuffer_detail,
        "notice_period_days": signals.get("notice_period_days", 999),
        "open_to_work_flag": bool(signals.get("open_to_work_flag", False)),
        "recruiter_response_rate": signals.get("recruiter_response_rate", 0.0) or 0.0,
        "interview_completion_rate": signals.get("interview_completion_rate", 0.0) or 0.0,
        "days_inactive": days_inactive if days_inactive is not None else 9999,
        "profile_completeness_score": signals.get("profile_completeness_score", 0) or 0,
        "github_activity_score": github_score,
        "skill_names": sorted(skill_names),
        "n_skills": len(skills),
        "raw_history_len": len(history),
    }
