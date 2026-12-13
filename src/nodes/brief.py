"""Brief node: deterministic insufficient-data/API-error brief or LLM narrative."""

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import COUNT_CONFIDENCE_RULES, IQR_SPREAD_RATIO_LIMIT, MIN_BRIEF_POSTINGS
from src.llm import safe_structured_call
from src.state import AgentState, BriefNarrative, Insight, MarketBrief, MarketStats
from src.stats import (
    classify_count_confidence,
    format_salary,
    suggested_title_from_postings,
)

OUTLOOK_LABELS = ("Favourable", "Competitive", "Hard to fill")

BRIEF_SYSTEM = (
    "Write a concise, grounded hiring market brief. Use the exact placeholders "
    "{n_postings}, {total_available}, {median_salary}, {iqr_range}, and {disclosure_pct} "
    "where numbers belong—never invent numbers. Do NOT use outlook words "
    "('Favourable', 'Competitive', 'Hard to fill') or trend words like 'remains' "
    "anywhere in your text, because the outlook card displays the label separately."
)


def _format_placeholders(stats: dict[str, Any]) -> dict[str, str]:
    """Build exact string replacements from deterministic stats."""
    med = format_salary(stats.get("median_salary"), stats["country_code"])
    return {
        "n_postings": str(stats["n_postings"]),
        "total_available": f"{stats['total_available']:,}",
        "median_salary": med,
        "iqr_range": str(stats.get("iqr_range", "N/A")),
        "disclosure_pct": f"{stats['disclosure_pct']}%",
    }


def _has_competing_outlook(text: str, outlook: str) -> bool:
    """Detect any competing outlook term without rewriting ordinary prose."""
    for label in OUTLOOK_LABELS:
        if label.lower() != outlook.lower():
            if re.search(rf"\b{re.escape(label)}\b", text, re.IGNORECASE):
                return True
    return False


def _substitute(text: str, mapping: dict[str, str]) -> str:
    """Substitute placeholders and strip any unknown {placeholder} braces."""
    for key, val in mapping.items():
        text = text.replace(f"{{{key}}}", val)
    return re.sub(r"\{[a-zA-Z0-9_]+\}", "", text).strip()


def _build_audit_notes(state: AgentState, stats: dict[str, Any]) -> list[str]:
    """Assemble complete deterministic run notes including full clarifying Q&A."""
    notes = list(state.get("run_notes", []))
    for qa in state.get("clarify_history", []):
        notes.append(f"Clarifying Q&A: Asked '{qa['q']}' Answered '{qa['a']}'.")
    raw_n = stats.get("raw_fetched_count", stats["n_postings"])
    gate_n = stats.get("gate_passed_count", stats["n_postings"])
    dupes_n = max(0, gate_n - stats["n_postings"])
    dupe_word = "duplicate" if dupes_n == 1 else "duplicates"
    notes.append(
        f"Filtering: {raw_n} fetched, {gate_n} matched title, "
        f"{dupes_n} {dupe_word} removed, {stats['n_postings']} analysed."
    )
    notes.append(
        f"Salary basis: {stats['disclosed_count']} postings with disclosed pay; "
        f"{stats['predicted_count']} predicted salaries excluded."
    )
    rules = ", ".join(f">={n} {lbl}" for n, lbl in COUNT_CONFIDENCE_RULES)
    notes.append(
        f"Confidence thresholds: {rules} (salary downgraded 1 tier if IQR/median > {IQR_SPREAD_RATIO_LIMIT})."
    )
    notes.append(f"Broadening: {state.get('retry_count', 0)} broadening steps.")
    notes.append(
        "Source limitations: descriptions are truncated by Adzuna (skill shares are lower bounds); "
        "sample is top-ranked by Adzuna, not random."
    )
    for err in state.get("errors", []):
        notes.append(f"Warning: {err}")
    return notes


def _build_insights(
    stats: dict[str, Any],
    top_skills: list[tuple[str, int]],
    skill_evidence: dict[str, list[str]],
) -> list[Insight]:
    """Construct traceable Insight objects with real per-skill evidence IDs."""
    med = format_salary(stats.get("median_salary"), stats["country_code"])
    demand_ids = [it["id"] for it in stats.get("demand_evidence", [])]
    salary_ids = [it["id"] for it in stats.get("salary_evidence", [])]
    top_skill_str = ", ".join(f"{n} ({c})" for n, c in top_skills[:3]) or "N/A"
    top_skill_cnt = top_skills[0][1] if top_skills else 0
    skill_ids: list[str] = []
    for name, _ in top_skills[:3]:
        for pid in skill_evidence.get(name, []):
            if pid not in skill_ids:
                skill_ids.append(pid)
    return [
        Insight(
            title="Market volume & title match",
            text=(
                f"{stats['total_available']:,} listings found; {stats['n_postings']} analysed "
                f"({stats.get('title_gate_pct', 100.0)}% passed the title gate)."
            ),
            confidence=classify_count_confidence(stats["n_postings"]),
            n_postings=stats["n_postings"],
            evidence_ids=demand_ids,
        ),
        Insight(
            title="Employer-disclosed compensation",
            text=f"Median {med} (IQR {stats['iqr_range']}) across {stats['disclosed_count']} disclosed postings.",
            confidence=stats.get("salary_confidence", "Low"),
            n_postings=stats["disclosed_count"],
            evidence_ids=salary_ids,
        ),
        Insight(
            title="Top concrete skills",
            text=f"Leading tools: {top_skill_str}.",
            confidence=classify_count_confidence(top_skill_cnt),
            n_postings=top_skill_cnt,
            evidence_ids=skill_ids[:5],
        ),
    ]


def _insufficient_data_brief(
    role: str,
    location: str,
    stats: dict[str, Any],
    run_notes: list[str],
) -> dict[str, Any]:
    """Emit a deterministic brief when postings < 5 or Adzuna API failed."""
    n = stats["n_postings"]
    market_stats = MarketStats.model_validate(stats)
    if stats.get("api_failed"):
        headline = f"Data source unreachable for {role} in {location}"
        summary = "Adzuna API returned errors across all pages; no live postings could be retrieved."
        first_move = "Verify ADZUNA_APP_ID / ADZUNA_APP_KEY or network connectivity and retry."
    else:
        headline = f"Insufficient data for {role} in {location} ({n} postings found)"
        summary = (
            f"Only {n} relevant postings matched after broadening, below the "
            f"minimum threshold of {MIN_BRIEF_POSTINGS} for reliable market analysis."
        )
        first_move = "Widen the job title or target a larger metro area and re-run."

    brief = MarketBrief(
        headline=headline,
        market_summary=summary,
        compensation_summary="Compensation metrics are omitted due to insufficient sample size.",
        skills_summary="Skill extraction skipped due to insufficient sample size.",
        first_move=first_move,
        suggested_title=role,
        salary_band=market_stats.iqr_range,
        lead_skills=[],
        insights=[],
        stats=market_stats,
        top_skills=[],
        evidence_posting_ids=market_stats.evidence_posting_ids,
        run_notes=run_notes,
    )
    return {"brief": brief.model_dump()}


def write_brief(state: AgentState) -> dict[str, Any]:
    """Assemble final MarketBrief with Python-injected metrics and evidence IDs."""
    stats = state["stats"]
    assert stats is not None
    plan = state.get("search_plan")
    role = plan.title_variants[0] if plan else "Target Role"
    location = plan.location if plan else "Target Market"
    run_notes = _build_audit_notes(state, stats)

    if stats["n_postings"] < MIN_BRIEF_POSTINGS or stats.get("api_failed"):
        return _insufficient_data_brief(role, location, stats, run_notes)

    top_skills = state.get("merged_skills", [])
    skills_text = ", ".join(f"{name} ({cnt})" for name, cnt in top_skills[:8]) or "N/A"
    prompt = (
        f"Role: {role}\nLocation: {location}\n"
        f"Required Outlook Label: {stats['outlook']}\n"
        f"Total Found: {stats['total_available']} | Sample Analysed: {stats['n_postings']}\n"
        f"Top companies: {stats['top_companies']}\nTop skills: {skills_text}\n"
        "Use {n_postings}, {total_available}, {median_salary}, {iqr_range}, and {disclosure_pct}."
    )
    subs = _format_placeholders(stats)
    template = BriefNarrative(
        headline=f"{stats['outlook']} market for {role} in {location} ({{n_postings}} analysed)",
        market_summary="Analysed {n_postings} postings out of {total_available} found.",
        compensation_summary="Median {median_salary}, IQR {iqr_range} ({disclosure_pct} disclosed).",
        skills_summary=f"Top skills: {skills_text}.",
        first_move=f"Lead with {skills_text} at {{iqr_range}}.",
    )
    try:
        narrative = safe_structured_call(
            BriefNarrative,
            [SystemMessage(content=BRIEF_SYSTEM), HumanMessage(content=prompt)],
            temperature=0.2,
        )
    except Exception:
        run_notes.append("Narrative LLM unavailable; used deterministic brief template.")
        narrative = template

    fields = {
        key: _substitute(getattr(narrative, key), subs)
        for key in ("headline", "market_summary", "compensation_summary", "skills_summary", "first_move")
    }
    if any(_has_competing_outlook(val, stats["outlook"]) for val in fields.values()):
        run_notes.append("Narrative contained competing outlook wording; used deterministic brief template.")
        fields = {
            key: _substitute(getattr(template, key), subs)
            for key in ("headline", "market_summary", "compensation_summary", "skills_summary", "first_move")
        }

    market_stats = MarketStats.model_validate(stats)
    brief = MarketBrief(
        **fields,
        suggested_title=suggested_title_from_postings(state.get("postings", []), role),
        salary_band=market_stats.iqr_range,
        lead_skills=[name for name, _ in top_skills[:5]],
        insights=_build_insights(stats, top_skills, state.get("skill_evidence", {})),
        stats=market_stats,
        top_skills=top_skills,
        evidence_posting_ids=market_stats.evidence_posting_ids,
        run_notes=run_notes,
    )
    return {"brief": brief.model_dump()}
