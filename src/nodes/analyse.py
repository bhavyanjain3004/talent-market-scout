"""Analysis nodes: compute_stats, parallel Send extract_skills, merge_skills."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from src.config import DEFAULT_COUNTRY, MIN_BRIEF_POSTINGS, SKILL_CHUNK_SIZE
from src.llm import safe_structured_call
from src.state import AgentState, PostingSkillBatch
from src.stats import compute_market_stats, merge_posting_skills

SKILL_SYSTEM = (
    "For each posting ID, extract ONLY concrete technologies, programming languages, "
    "frameworks, databases, cloud platforms, and named tools (e.g. Python, Java, AWS, "
    "Docker, React, SQL). Never extract abstract concepts, job titles, or soft skills."
)


def compute_stats(state: AgentState) -> dict[str, Any]:
    """Compute deterministic market metrics in pure Python."""
    plan = state.get("search_plan")
    country_code = plan.country_code if plan else DEFAULT_COUNTRY
    postings = state.get("postings", [])
    stats = compute_market_stats(
        postings=postings,
        total_available=state.get("total_available", 0),
        country_code=country_code,
        raw_fetched_count=state.get("raw_fetched_count", 0),
        gate_passed_count=state.get("gate_passed_count", 0),
        api_failed=state.get("api_failed", False),
    )
    return {"stats": stats}


def fan_out_skills(state: AgentState) -> list[Send] | str:
    """Route to write_brief if < 5 postings, else fan out skill chunks via Send."""
    postings = state.get("postings", [])
    if len(postings) < MIN_BRIEF_POSTINGS:
        return "write_brief"
    chunks = [
        postings[i : i + SKILL_CHUNK_SIZE]
        for i in range(0, len(postings), SKILL_CHUNK_SIZE)
    ]
    return [Send("extract_skills", {"chunk": chunk}) for chunk in chunks]


def extract_skills(state: dict[str, Any]) -> dict[str, Any]:
    """Extract per-posting concrete skills; fail gracefully on LLM errors."""
    chunk: list[dict[str, Any]] = state.get("chunk", [])
    snippets = "\n".join(
        f"[{p.get('id', '')}] {p.get('title', '')}: {str(p.get('description', ''))[:240]}"
        for p in chunk
    )
    try:
        output = safe_structured_call(
            PostingSkillBatch,
            [SystemMessage(content=SKILL_SYSTEM), HumanMessage(content=snippets)],
        )
        by_id = {item.id: item.skills for item in output.items if item.id}
        return {"llm_posting_skills": [by_id]}
    except Exception as exc:
        return {"llm_posting_skills": [{}], "errors": [f"Skill batch failed: {type(exc).__name__}"]}


def merge_skills(state: AgentState) -> dict[str, Any]:
    """Merge deterministic + LLM per-posting skills via union (zero double counting)."""
    merged, skill_evidence = merge_posting_skills(
        postings=state.get("postings", []),
        llm_batches=state.get("llm_posting_skills", []),
    )
    return {"merged_skills": merged, "skill_evidence": skill_evidence}
