import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import extract_features
from src import disqualifiers as DQ


def _cand(title, company, industry, description, years=6, extra_history=None):
    hist = [{
        "company": company, "title": title, "start_date": "2019-01-01", "end_date": None,
        "duration_months": 60, "is_current": True, "industry": industry,
        "company_size": "201-500", "description": description,
    }]
    if extra_history:
        hist = extra_history + hist
    return {
        "candidate_id": "CAND_0000099",
        "profile": {
            "headline": title, "summary": description, "location": "Pune",
            "country": "India", "years_of_experience": years, "current_title": title,
            "current_company": company, "current_company_size": "201-500", "current_industry": industry,
        },
        "career_history": hist,
        "education": [],
        "skills": [{"name": "Python", "proficiency": "expert", "endorsements": 5, "duration_months": 60}],
        "redrob_signals": {"willing_to_relocate": True, "notice_period_days": 30, "open_to_work_flag": True,
                            "recruiter_response_rate": 0.7, "last_active_date": "2026-06-25",
                            "interview_completion_rate": 0.8, "profile_completeness_score": 90,
                            "github_activity_score": 40},
    }


def test_pure_research_hard_gated():
    cand = _cand("Research Scientist", "MIT", "academia",
                 "Published papers on transformer architectures with no production deployment.")
    feat = extract_features(cand)
    penalty, reasons = DQ.evaluate(feat)
    assert penalty == float("-inf")


def test_all_consulting_career_hard_gated():
    cand = _cand("Data Engineer", "TCS", "IT Services", "Built ETL pipelines for a client.")
    feat = extract_features(cand)
    penalty, reasons = DQ.evaluate(feat)
    assert penalty == float("-inf")


def test_consulting_with_prior_product_company_not_gated():
    prior = [{
        "company": "Flipkart", "title": "Software Engineer", "start_date": "2015-01-01",
        "end_date": "2018-12-31", "duration_months": 48, "is_current": False,
        "industry": "E-commerce", "company_size": "5001-10000",
        "description": "Built a production ranking system for search at scale.",
    }]
    cand = _cand("Data Engineer", "TCS", "IT Services", "Client ETL work.", extra_history=prior)
    feat = extract_features(cand)
    penalty, reasons = DQ.evaluate(feat)
    assert penalty != float("-inf")


def test_normal_engineer_not_gated():
    cand = _cand("ML Engineer", "Flipkart", "E-commerce",
                 "Shipped a production ranking and retrieval system used by real users at scale, "
                 "using embeddings, FAISS, and NDCG-based offline evaluation.")
    feat = extract_features(cand)
    penalty, reasons = DQ.evaluate(feat)
    assert penalty > 0


def test_keyword_stuffer_heavily_penalized_not_hard_gated():
    cand = _cand("HR Manager", "Acme Corp", "HR", "Managed recruiting and onboarding.")
    cand["skills"] = [
        {"name": kw, "proficiency": "expert", "endorsements": 3, "duration_months": 24}
        for kw in ["RAG", "Pinecone", "LLM", "Embeddings", "Fine-tuning", "LangChain"]
    ]
    feat = extract_features(cand)
    penalty, reasons = DQ.evaluate(feat)
    assert penalty != float("-inf")
    assert penalty < 0.2
    assert any("keyword" in r.lower() for r in reasons)
