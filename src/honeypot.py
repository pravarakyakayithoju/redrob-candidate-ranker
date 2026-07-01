"""
Detect the ~80 honeypot candidates with subtly impossible profiles, per
submission_spec.md Section 7: "8 years of experience at a company founded
3 years ago; 'expert' proficiency in 10 skills with 0 years used."
"""
from __future__ import annotations
from . import constants as C


def check_honeypot(cand: dict) -> tuple[bool, list[str]]:
    reasons = []
    profile = cand["profile"]
    history = cand.get("career_history", [])
    skills = cand.get("skills", [])

    years_exp = profile.get("years_of_experience", 0) or 0
    total_months = sum(r.get("duration_months", 0) or 0 for r in history)
    total_years = total_months / 12.0

    if total_years > 0 and (years_exp > total_years * 2.5 + 2 or total_years > years_exp * 2.5 + 2):
        reasons.append(
            f"years_of_experience={years_exp} inconsistent with career_history total "
            f"({total_years:.1f} yrs across {len(history)} roles)"
        )

    expert_zero_duration = [
        s["name"] for s in skills
        if s.get("proficiency") == "expert" and (s.get("duration_months") or 0) <= 2
    ]
    if len(expert_zero_duration) >= 2:
        reasons.append(f"'expert' proficiency with ~0 duration on {len(expert_zero_duration)} skills: {expert_zero_duration[:5]}")

    for r in history:
        comp = (r.get("company") or "").lower()
        founding = C.KNOWN_COMPANY_FOUNDING_YEAR.get(comp)
        if founding:
            try:
                start_year = int((r.get("start_date") or "9999")[:4])
                if start_year < founding:
                    reasons.append(f"role at {r.get('company')} starts {start_year}, before company founded ({founding})")
            except ValueError:
                pass

    dated = []
    for r in history:
        try:
            start = r.get("start_date")
            end = r.get("end_date") or "9999-12-31"
            if start:
                dated.append((start, end, r.get("company")))
        except Exception:
            pass
    dated.sort()
    for i in range(len(dated) - 1):
        _, end_i, comp_i = dated[i]
        start_next, _, comp_next = dated[i + 1]
        if comp_i != comp_next and start_next < end_i:
            reasons.append(f"overlapping full-time roles: {comp_i} and {comp_next}")
            break

    return (len(reasons) > 0, reasons)
