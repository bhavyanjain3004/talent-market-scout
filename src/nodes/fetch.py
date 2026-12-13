"""Fetch loop nodes: call_model (enforced tool calls), collect_postings, broaden_search."""

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.config import BROADEN_STEPS, COUNTRY_CONFIGS, ROLE_EXPANSIONS
from src.llm import get_tool_llm
from src.state import AgentState, SearchPlan
from src.stats import dedupe_postings, filter_relevant_postings
from src.tools.adzuna import search_adzuna

FETCH_SYSTEM = (
    "You are a job-data fetcher. Call `search_adzuna` once per title variant using "
    "the exact location, country_code, max_days_old, and target_count provided."
)


def _canonical_tool_calls(plan: SearchPlan) -> list[dict[str, Any]]:
    """Build expected search_adzuna tool_calls (one per title variant)."""
    per_variant = max(50, plan.target_count // max(1, len(plan.title_variants)))
    return [
        {
            "name": "search_adzuna",
            "args": {
                "query": variant,
                "location": plan.location,
                "country_code": plan.country_code,
                "max_days_old": plan.max_days_old,
                "target_count": per_variant,
            },
            "id": f"call_adzuna_{idx}",
        }
        for idx, variant in enumerate(plan.title_variants)
    ]


def _matches_plan(tool_calls: list[dict[str, Any]], plan: SearchPlan) -> bool:
    """Verify every title variant, location, country, and date window matches plan."""
    if not tool_calls:
        return False
    expected = {v.strip().lower() for v in plan.title_variants}
    seen: set[str] = set()
    for call in tool_calls:
        if call.get("name") != "search_adzuna":
            return False
        args = call.get("args", {})
        q = str(args.get("query", "")).strip().lower()
        if (
            q not in expected
            or str(args.get("location", "")).strip().lower() != plan.location.strip().lower()
            or str(args.get("country_code", "")).lower() != plan.country_code
            or int(args.get("max_days_old", -1)) != plan.max_days_old
        ):
            return False
        seen.add(q)
    return seen == expected


def call_model(state: AgentState) -> dict[str, Any]:
    """Invoke tool-bound LLM; enforce canonical tool calls if missing or drifted."""
    plan = state["search_plan"]
    assert plan is not None
    variants_str = ", ".join(f"'{v}'" for v in plan.title_variants)
    prompt = (
        f"Call search_adzuna once for each title variant [{variants_str}] with "
        f"location='{plan.location}', country_code='{plan.country_code}', "
        f"max_days_old={plan.max_days_old}, target_count={plan.target_count}."
    )
    notes: list[str] = []
    llm_failed = False
    try:
        ai_msg = get_tool_llm([search_adzuna]).invoke(
            [SystemMessage(content=FETCH_SYSTEM), HumanMessage(content=prompt)]
        )
        tool_calls = getattr(ai_msg, "tool_calls", []) or []
    except Exception:
        tool_calls = []
        llm_failed = True

    if llm_failed:
        ai_msg = AIMessage(content="", tool_calls=_canonical_tool_calls(plan))
        notes.append("Tool-calling LLM unavailable; used canonical SearchPlan tool calls.")
    elif not _matches_plan(tool_calls, plan):
        ai_msg = AIMessage(content="", tool_calls=_canonical_tool_calls(plan))
        notes.append("Tool call corrected to match approved SearchPlan.")

    return {"messages": [ai_msg], **({"run_notes": notes} if notes else {})}


def collect_postings(state: AgentState) -> dict[str, Any]:
    """Extract ToolMessage.artifact, dedupe, and apply title-token relevance gate."""
    plan = state["search_plan"]
    assert plan is not None
    existing = list(state.get("postings", []))
    total_available = state.get("total_available", 0)
    errors: list[str] = []
    raw_batch: list[dict[str, Any]] = []
    any_failed = state.get("api_failed", False)

    for msg in reversed(state.get("messages", [])):
        if not isinstance(msg, ToolMessage):
            break
        artifact = getattr(msg, "artifact", None) or {}
        raw_batch.extend(artifact.get("postings", []))
        total_available = max(total_available, int(artifact.get("total_available", 0)))
        errors.extend(artifact.get("errors", []))
        if artifact.get("api_failed"):
            any_failed = True

    relevant = filter_relevant_postings(raw_batch, plan.title_variants)
    merged, _ = dedupe_postings(relevant, existing)

    return {
        "postings": merged,
        "raw_fetched_count": state.get("raw_fetched_count", 0) + len(raw_batch),
        "gate_passed_count": state.get("gate_passed_count", 0) + len(relevant),
        "total_available": total_available,
        "api_failed": any_failed and len(merged) == 0,
        "errors": errors,
    }


def broaden_search(state: AgentState) -> dict[str, Any]:
    """Broaden SearchPlan using synonym table (keeping multi-word titles) or scope."""
    plan = state["search_plan"]
    assert plan is not None
    retry_count = state.get("retry_count", 0)
    step_key, step_desc = BROADEN_STEPS[min(retry_count, len(BROADEN_STEPS) - 1)]

    updates: dict[str, Any] = {}
    note = f"Broadened search (attempt {retry_count + 1}): {step_desc}."
    if step_key == "expand_titles":
        base = plan.title_variants[0]
        extra = ROLE_EXPANSIONS.get(base.strip().lower(), [f"{base} Specialist"])
        variants = list(dict.fromkeys([*plan.title_variants, *extra]))
        updates["title_variants"] = variants[:5]
    elif step_key == "widen_scope":
        new_loc = COUNTRY_CONFIGS[plan.country_code]["default_location"]
        new_days = min(90, plan.max_days_old + 30)
        updates["location"] = new_loc
        updates["max_days_old"] = new_days
        note = f"Location widened from {plan.location} to {new_loc}; window widened to {new_days}d."

    new_plan: SearchPlan = plan.model_copy(update=updates)
    return {
        "search_plan": new_plan,
        "retry_count": retry_count + 1,
        "run_notes": [note],
    }
