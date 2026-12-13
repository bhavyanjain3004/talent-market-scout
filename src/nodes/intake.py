"""Intake node: reads Store prefs, parses HiringRequest, resolves country cleanly."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore

from src.config import (
    AMBIGUOUS_CITIES,
    COUNTRY_CONFIGS,
    GENERIC_ROLES,
    UNSUPPORTED_LOCATIONS,
    CountryCode,
)
from src.llm import safe_structured_call
from src.locations import mentions, resolve_country_from_text
from src.state import AgentState, HiringRequest

INTAKE_SYSTEM = (
    "Extract the target job role, location, and optional seniority from the user's "
    "talent market query. Do not invent a location or role if missing."
)


def _fallback_parse(raw_query: str) -> HiringRequest:
    """Deterministic fallback parser if structured LLM intake fails."""
    parts = [p.strip() for p in raw_query.split(",", 1)]
    return HiringRequest(role=parts[0], location=parts[1] if len(parts) > 1 else "")


def _resolve_location(location: str) -> tuple[CountryCode | None, bool, bool, bool]:
    """Resolve country_code and (ambiguous, unsupported, unknown) flags."""
    loc_key = location.strip().lower()
    if not loc_key:
        return None, False, False, True
    for city in AMBIGUOUS_CITIES:
        if mentions(loc_key, city):
            explicit = resolve_country_from_text(loc_key)
            if explicit and any(mentions(loc_key, a) for a in ("uk", "gb", "us", "usa", "in", "india")):
                return explicit, False, False, False
            return None, True, False, False
    for unsupported in UNSUPPORTED_LOCATIONS:
        if mentions(loc_key, unsupported):
            return None, False, True, False
    resolved = resolve_country_from_text(loc_key)
    if resolved:
        return resolved, False, False, False
    return None, False, False, True


def _build_questions(
    req: HiringRequest,
    is_unknown_loc: bool,
    stored_cc: CountryCode | None = None,
) -> list[dict[str, Any]]:
    """Build Pause 1 clarifying questions for generic roles or ambiguous/unknown locations."""
    questions: list[dict[str, Any]] = []
    role_key = req.role.strip().lower()
    if role_key in GENERIC_ROLES or not role_key:
        options = GENERIC_ROLES.get(
            role_key, ["Software Engineer", "Data Analyst", "Product Manager"]
        )
        questions.append(
            {
                "id": "role",
                "q": f"Which kind of {req.role or 'role'} should I scout?",
                "options": options,
            }
        )
    loc_key = req.location.strip().lower()
    if req.is_location_ambiguous:
        city = next((c for c in AMBIGUOUS_CITIES if mentions(loc_key, c)), loc_key)
        options = AMBIGUOUS_CITIES.get(city, ["United States (us)", "United Kingdom (gb)"])
        questions.append({"id": "location", "q": f"Which {req.location} did you mean?", "options": options})
    elif req.is_location_unsupported:
        country_label = next(
            (lbl for k, lbl in UNSUPPORTED_LOCATIONS.items() if mentions(loc_key, k)),
            req.location,
        )
        questions.append(
            {
                "id": "location",
                "q": f"{req.location} ({country_label}) isn't supported (India, US, UK). Pick a supported market:",
                "options": [f"{COUNTRY_CONFIGS[c]['default_location']} ({c})" for c in ("in", "us", "gb")],
            }
        )
    elif is_unknown_loc:
        loc_label = req.location or "that location"
        codes = ["in", "us", "gb"]
        if stored_cc in codes:
            codes.remove(stored_cc)
            codes.insert(0, stored_cc)
        default_opt = (
            f"{COUNTRY_CONFIGS[stored_cc]['default_location']} ({stored_cc})"
            if stored_cc
            else None
        )
        questions.append(
            {
                "id": "location",
                "q": f"Which country is {loc_label} in?",
                "options": [f"{COUNTRY_CONFIGS[c]['default_location']} ({c})" for c in codes],
                **({"default": default_opt} if default_opt else {}),
            }
        )
    return questions


def intake_node(state: AgentState, *, store: BaseStore) -> dict[str, Any]:
    """Parse user query, apply Store preferences, and flag clarifications."""
    user_id = state.get("user_id", "default")
    pref_item = store.get(("users", user_id, "prefs"), "country")
    stored_cc: CountryCode | None = pref_item.value.get("country_code") if pref_item else None
    raw_query = state.get("raw_query", "").strip()
    if not raw_query and state.get("messages"):
        raw_query = str(state["messages"][-1].content)

    try:
        parsed = safe_structured_call(
            HiringRequest,
            [SystemMessage(content=INTAKE_SYSTEM), HumanMessage(content=raw_query)],
        )
    except Exception:
        parsed = _fallback_parse(raw_query)

    country_code, is_ambig, is_unsup, is_unknown = _resolve_location(parsed.location)
    is_generic = parsed.role.strip().lower() in GENERIC_ROLES

    req = parsed.model_copy(
        update={
            "country_code": country_code,
            "is_role_generic": is_generic,
            "is_location_ambiguous": is_ambig,
            "is_location_unsupported": is_unsup,
        }
    )
    questions = _build_questions(req, is_unknown, stored_cc)
    notes: list[str] = []
    if is_unknown and stored_cc:
        notes.append(f"Applied saved country preference ({stored_cc.upper()}) as default.")
    if country_code and not is_ambig and not is_unsup and not is_unknown:
        store.put(("users", user_id, "prefs"), "country", {"country_code": country_code})
        notes.append(f"Resolved market country to {country_code.upper()}.")

    return {
        "raw_query": raw_query,
        "hiring_request": req,
        "clarify_questions": questions,
        "clarify_rounds": 0,
        "run_notes": notes,
    }
