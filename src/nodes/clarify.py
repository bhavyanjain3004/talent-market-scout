"""Clarify node (Pause 1): human-in-the-loop disambiguation."""

import re
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from src.config import (
    AMBIGUOUS_CITIES,
    COUNTRY_CONFIGS,
    DEFAULT_COUNTRY,
    GENERIC_ROLES,
    MAX_CLARIFY_ROUNDS,
    VAGUE_ANSWERS,
    CountryCode,
)
from src.locations import mentions, resolve_country_from_text
from src.state import AgentState, HiringRequest


def _clean_location_label(answer: str) -> str:
    """Strip trailing '(gb)' style country tag from a selected location chip."""
    return re.sub(r"\s*\((in|us|gb)\)\s*$", "", answer, flags=re.IGNORECASE).strip()


def _is_vague(answer: str) -> bool:
    """Check if user response is blank or non-committal."""
    return answer.strip().lower() in VAGUE_ANSWERS


def _apply_defaults(req: HiringRequest, store: BaseStore, user_id: str) -> tuple[HiringRequest, list[str]]:
    """Fill unresolved role or location with transparent assumptions (never store assumed)."""
    notes: list[str] = []
    role = req.role
    location = req.location
    pref = store.get(("users", user_id, "prefs"), "country")
    stored_cc: CountryCode | None = pref.value.get("country_code") if pref else None
    country: CountryCode = req.country_code or stored_cc or DEFAULT_COUNTRY

    if req.is_role_generic or role.strip().lower() in GENERIC_ROLES:
        options = GENERIC_ROLES.get(role.strip().lower(), ["Software Engineer"])
        role = options[0]
        notes.append(f"No clear role answer; assumed '{role}'.")
    if req.is_location_ambiguous:
        city = next((c for c in AMBIGUOUS_CITIES if mentions(location, c)), "")
        if city and AMBIGUOUS_CITIES[city]:
            first = AMBIGUOUS_CITIES[city][0]
            country = resolve_country_from_text(first) or country
            location = _clean_location_label(first)
        else:
            location = COUNTRY_CONFIGS[country]["default_location"]
        notes.append(f"Ambiguous location skipped; assumed '{location}' ({country.upper()}).")
    elif req.is_location_unsupported or not location.strip() or req.country_code is None:
        if not location.strip() or req.is_location_unsupported:
            location = COUNTRY_CONFIGS[country]["default_location"]
        notes.append(f"No clear country answer; assumed '{location}' ({country.upper()}).")

    updated = req.model_copy(
        update={
            "role": role,
            "location": location,
            "country_code": country,
            "is_role_generic": False,
            "is_location_ambiguous": False,
            "is_location_unsupported": False,
        }
    )
    return updated, notes


def _resolve_answers(
    req: HiringRequest,
    questions: list[dict[str, Any]],
    answers: dict[str, str],
) -> tuple[str, str, CountryCode | None, list[dict[str, Any]], list[dict[str, str]]]:
    """Apply user answers to role/location/country and collect history + vague items."""
    remaining: list[dict[str, Any]] = []
    history: list[dict[str, str]] = []
    role, location = req.role, req.location
    country: CountryCode | None = req.country_code
    for q in questions:
        qid = q["id"]
        ans = str(answers.get(qid, "")).strip()
        history.append({"q": q["q"], "a": ans or "(skipped)"})
        if _is_vague(ans):
            remaining.append(q)
            continue
        if qid == "role":
            role = ans
        elif qid == "location":
            resolved = resolve_country_from_text(ans)
            if resolved:
                country = resolved
            cleaned = _clean_location_label(ans)
            country_names = {c["default_location"].lower() for c in COUNTRY_CONFIGS.values()}
            if req.is_location_unsupported and country:
                location = COUNTRY_CONFIGS[country]["default_location"]
            elif cleaned.lower() in country_names and location.strip():
                pass
            elif cleaned:
                location = cleaned
    return role, location, country, remaining, history


def clarify_user(state: AgentState, *, store: BaseStore) -> dict[str, Any]:
    """Pause 1: interrupt for clarifying questions, re-ask once on vague input."""
    questions = state.get("clarify_questions", [])
    response = interrupt({"type": "clarify", "questions": questions})

    req = state["hiring_request"]
    assert req is not None
    user_id = state.get("user_id", "default")
    rounds = state.get("clarify_rounds", 0) + 1
    answers: dict[str, str] = response if isinstance(response, dict) else {"raw": str(response)}

    if answers.get("_skip") == "true" or any(str(v).strip().lower() == "skip" for v in answers.values()):
        updated_req, notes = _apply_defaults(req, store, user_id)
        history = [{"q": q["q"], "a": "(skipped)"} for q in questions]
        return {
            "hiring_request": updated_req,
            "clarify_questions": [],
            "clarify_rounds": rounds,
            "clarify_history": history,
            "run_notes": notes,
        }

    role, location, country, remaining, history = _resolve_answers(req, questions, answers)
    if remaining and rounds < MAX_CLARIFY_ROUNDS:
        return {
            "hiring_request": req.model_copy(update={"role": role, "location": location, "country_code": country}),
            "clarify_questions": remaining,
            "clarify_rounds": rounds,
            "clarify_history": history,
        }

    notes: list[str] = []
    updated_req = req.model_copy(
        update={
            "role": role,
            "location": location,
            "country_code": country,
            "is_role_generic": any(q["id"] == "role" for q in remaining),
            "is_location_ambiguous": any(q["id"] == "location" for q in remaining),
            "is_location_unsupported": False,
        }
    )
    if remaining or updated_req.country_code is None:
        updated_req, notes = _apply_defaults(updated_req, store, user_id)
    elif updated_req.country_code:
        store.put(("users", user_id, "prefs"), "country", {"country_code": updated_req.country_code})
        notes.append(f"Resolved market country to {updated_req.country_code.upper()}.")

    return {
        "hiring_request": updated_req,
        "clarify_questions": [],
        "clarify_rounds": rounds,
        "clarify_history": history,
        "run_notes": notes,
    }
