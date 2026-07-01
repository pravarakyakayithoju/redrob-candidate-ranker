import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.honeypot import check_honeypot


def _base_candidate(**overrides):
    cand = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "current_title": "AI Engineer",
            "years_of_experience": 6,
        },
        "career_history": [
            {"company": "Acme Corp", "title": "AI Engineer", "start_date": "2020-01-01",
             "end_date": None, "duration_months": 60, "is_current": True,
             "industry": "Software", "company_size": "51-200",
             "description": "Built a production retrieval and ranking system for search."},
        ],
        "skills": [
            {"name": "Python", "proficiency": "expert", "endorsements": 10, "duration_months": 60},
        ],
        "redrob_signals": {},
    }
    cand.update(overrides)
    return cand


def test_clean_profile_not_flagged():
    is_hp, reasons = check_honeypot(_base_candidate())
    assert not is_hp, reasons


def test_years_inconsistent_with_history():
    cand = _base_candidate()
    cand["profile"]["years_of_experience"] = 20
    is_hp, reasons = check_honeypot(cand)
    assert is_hp
    assert any("inconsistent" in r for r in reasons)


def test_expert_zero_duration_skills():
    cand = _base_candidate(skills=[
        {"name": "RAG", "proficiency": "expert", "endorsements": 5, "duration_months": 0},
        {"name": "Pinecone", "proficiency": "expert", "endorsements": 5, "duration_months": 1},
        {"name": "LangChain", "proficiency": "expert", "endorsements": 5, "duration_months": 0},
    ])
    is_hp, reasons = check_honeypot(cand)
    assert is_hp


def test_company_predates_founding():
    cand = _base_candidate()
    cand["career_history"][0]["company"] = "OpenAI"
    cand["career_history"][0]["start_date"] = "2010-01-01"
    is_hp, reasons = check_honeypot(cand)
    assert is_hp
    assert any("before company founded" in r for r in reasons)


def test_keyword_stuffer_not_flagged_as_honeypot():
    cand = _base_candidate(
        profile={"current_title": "HR Manager", "years_of_experience": 6},
        career_history=[
            {"company": "Acme", "title": "HR Manager", "start_date": "2020-01-01",
             "end_date": None, "duration_months": 60, "is_current": True,
             "industry": "HR", "company_size": "51-200",
             "description": "Managed recruiting operations and onboarding."},
        ],
        skills=[
            {"name": kw, "proficiency": "expert", "endorsements": 3, "duration_months": 24}
            for kw in ["RAG", "Pinecone", "LLM", "Embeddings", "Fine-tuning", "LangChain"]
        ],
    )
    is_hp, reasons = check_honeypot(cand)
    assert not is_hp, reasons
