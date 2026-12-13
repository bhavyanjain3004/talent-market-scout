"""Plan nodes: build SearchPlan and Pause 2 (review_plan) interrupt."""

from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from src.config import DEFAULT_COUNTRY, DEFAULT_MAX_DAYS_OLD, DEFAULT_TARGET_COUNT
from src.locations import resolve_country_from_text
from src.state import AgentState, SearchPlan


def build_plan(state: AgentState) -> dict[str, Any]:
    """Construct an initial SearchPlan from the resolved HiringRequest."""
    req = state["hiring_request"]
    assert req is not None
    role = req.role.strip()
    variants = [role]
    if req.seniority and req.seniority.lower() not in role.lower():
        variants.append(f"{req.seniority} {role}")

    plan = SearchPlan(
        title_variants=variants,
        location=req.location.strip(),
        country_code=req.country_code or DEFAULT_COUNTRY,
        max_days_old=DEFAULT_MAX_DAYS_OLD,
        target_count=DEFAULT_TARGET_COUNT,
    )
    return {"search_plan": plan}


def review_plan(state: AgentState) -> dict[str, Any]:
    """Pause 2: allow user to approve or edit SearchPlan; re-resolve country safely."""
    if state.get("skip_plan_review", False):
        return {}

    plan = state["search_plan"]
    assert plan is not None
    edited = interrupt({"type": "approve_plan", "plan": plan.model_dump()})

    if isinstance(edited, dict):
        payload = dict(edited)
        loc = str(payload.get("location", "")).strip()
        if loc:
            resolved_cc = resolve_country_from_text(loc)
            if resolved_cc:
                payload["country_code"] = resolved_cc
        try:
            validated = SearchPlan.model_validate(payload)
        except ValidationError:
            return {"run_notes": ["Invalid plan edit ignored; kept original SearchPlan."]}
        was_edited = validated.model_dump() != plan.model_dump()
        tag = "edited" if was_edited else "approved"
        note = (
            f"Plan ({tag}): titles={validated.title_variants}, "
            f"location={validated.location}, country={validated.country_code.upper()}, "
            f"window={validated.max_days_old}d, target={validated.target_count}."
        )
        return {"search_plan": validated, "run_notes": [note]}
    return {}
