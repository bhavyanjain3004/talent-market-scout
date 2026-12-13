"""Pydantic schemas and LangGraph AgentState definition."""

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from src.config import CountryCode, DEFAULT_MAX_DAYS_OLD, DEFAULT_TARGET_COUNT


class HiringRequest(BaseModel):
    """Structured representation of the user's initial market query."""

    role: str = Field(description="Normalized or extracted target job role.")
    location: str = Field(description="Extracted city, state, or country name.")
    country_code: CountryCode | None = Field(
        default=None,
        description="Resolved Adzuna country code ('in', 'us', or 'gb') if unambiguous.",
    )
    seniority: str | None = Field(
        default=None,
        description="Optional seniority level if specified (e.g. Junior, Senior).",
    )
    is_role_generic: bool = Field(
        default=False,
        description="True if role is too broad (e.g. 'Engineer', 'Analyst').",
    )
    is_location_ambiguous: bool = Field(
        default=False,
        description="True if city matches multiple countries/states (e.g. 'Manchester').",
    )
    is_location_unsupported: bool = Field(
        default=False,
        description="True if location is outside supported countries (in, us, gb).",
    )


class SearchPlan(BaseModel):
    """Validated search parameters approved by the user before fetching."""

    title_variants: list[str] = Field(min_length=1, max_length=5)
    location: str = Field(min_length=1)
    country_code: CountryCode
    max_days_old: int = Field(default=DEFAULT_MAX_DAYS_OLD, ge=1, le=90)
    target_count: int = Field(default=DEFAULT_TARGET_COUNT, ge=10, le=500)


class PostingSkills(BaseModel):
    """Concrete technology skills extracted for a single posting."""

    id: str
    skills: list[str] = Field(default_factory=list)


class PostingSkillBatch(BaseModel):
    """Structured output for per-posting skill extraction."""

    items: list[PostingSkills] = Field(default_factory=list)


class Insight(BaseModel):
    """Single traceable market insight with confidence and evidence IDs."""

    title: str
    text: str
    confidence: Literal["High", "Medium", "Low"]
    n_postings: int
    evidence_ids: list[str] = Field(default_factory=list)


class MarketStats(BaseModel):
    """Deterministic market metrics computed in pure Python."""

    n_postings: int
    raw_fetched_count: int = 0
    title_gate_pct: float = 100.0
    total_available: int
    country_code: CountryCode
    currency: str
    salary_unit: str
    disclosed_count: int
    predicted_count: int
    disclosure_pct: float
    median_salary: float | None = None
    iqr_low: float | None = None
    iqr_high: float | None = None
    iqr_range: str = "N/A"
    confidence: Literal["High", "Medium", "Low"]
    salary_confidence: Literal["High", "Medium", "Low"] = "Low"
    outlook: Literal["Favourable", "Competitive", "Hard to fill", "Insufficient Data"]
    outlook_reason: str = ""
    api_failed: bool = False
    top_companies: list[tuple[str, int]] = Field(default_factory=list)
    evidence_posting_ids: list[str] = Field(default_factory=list)
    demand_evidence: list[dict[str, str]] = Field(default_factory=list)
    salary_evidence: list[dict[str, str]] = Field(default_factory=list)


class BriefNarrative(BaseModel):
    """LLM-generated narrative sections containing metric placeholders."""

    headline: str
    market_summary: str
    compensation_summary: str
    skills_summary: str
    first_move: str


class MarketBrief(BaseModel):
    """Final assembled market brief with deterministic stats and evidence IDs."""

    headline: str
    market_summary: str
    compensation_summary: str
    skills_summary: str
    first_move: str
    suggested_title: str = ""
    salary_band: str = "N/A"
    lead_skills: list[str] = Field(default_factory=list)
    insights: list[Insight] = Field(default_factory=list)
    stats: MarketStats
    top_skills: list[tuple[str, int]] = Field(default_factory=list)
    evidence_posting_ids: list[str] = Field(default_factory=list)
    run_notes: list[str] = Field(default_factory=list)


class AgentState(TypedDict):
    """Shared state across all LangGraph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    raw_query: str
    hiring_request: HiringRequest | None
    clarify_rounds: int
    clarify_questions: list[dict[str, Any]]
    clarify_history: Annotated[list[dict[str, str]], operator.add]
    skip_plan_review: bool
    search_plan: SearchPlan | None
    postings: list[dict[str, Any]]
    raw_fetched_count: int
    gate_passed_count: int
    total_available: int
    retry_count: int
    api_failed: bool
    stats: dict[str, Any] | None
    llm_posting_skills: Annotated[list[dict[str, list[str]]], operator.add]
    merged_skills: list[tuple[str, int]]
    skill_evidence: dict[str, list[str]]
    brief: dict[str, Any] | None
    run_notes: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
