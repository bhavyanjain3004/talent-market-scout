"""LangGraph StateGraph wiring, routing edges, MemorySaver, and InMemoryStore."""

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.memory import InMemoryStore

from src.config import MAX_RETRIES, MIN_VALID_POSTINGS
from src.nodes.analyse import compute_stats, extract_skills, fan_out_skills, merge_skills
from src.nodes.brief import write_brief
from src.nodes.clarify import clarify_user
from src.nodes.fetch import broaden_search, call_model, collect_postings
from src.nodes.intake import intake_node
from src.nodes.plan import build_plan, review_plan
from src.state import AgentState
from src.tools.adzuna import search_adzuna


def route_after_intake(state: AgentState) -> Literal["clarify_user", "build_plan"]:
    """Route to Pause 1 if clarifying questions exist, else build SearchPlan."""
    if state.get("clarify_questions"):
        return "clarify_user"
    return "build_plan"


def route_after_clarify(state: AgentState) -> Literal["clarify_user", "build_plan"]:
    """Re-ask once if vague answers left questions unresolved, else build plan."""
    if state.get("clarify_questions"):
        return "clarify_user"
    return "build_plan"


def route_after_collect(
    state: AgentState,
) -> Literal["broaden_search", "compute_stats"]:
    """Short-circuit on API failure, or broaden up to MAX_RETRIES if < 25 postings."""
    if state.get("api_failed"):
        return "compute_stats"
    postings = state.get("postings", [])
    retries = state.get("retry_count", 0)
    if len(postings) < MIN_VALID_POSTINGS and retries < MAX_RETRIES:
        return "broaden_search"
    return "compute_stats"


def build_graph(
    checkpointer: MemorySaver | None = None,
    store: InMemoryStore | None = None,
):
    """Compile the Talent Market Scout StateGraph with checkpointer and store."""
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify_user", clarify_user)
    builder.add_node("build_plan", build_plan)
    builder.add_node("review_plan", review_plan)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode([search_adzuna]))
    builder.add_node("collect_postings", collect_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("compute_stats", compute_stats)
    builder.add_node("extract_skills", extract_skills)
    builder.add_node("merge_skills", merge_skills)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", route_after_intake)
    builder.add_conditional_edges("clarify_user", route_after_clarify)
    builder.add_edge("build_plan", "review_plan")
    builder.add_edge("review_plan", "call_model")
    builder.add_conditional_edges(
        "call_model",
        tools_condition,
        {"tools": "tools", END: "collect_postings"},
    )
    builder.add_edge("tools", "collect_postings")
    builder.add_conditional_edges("collect_postings", route_after_collect)
    builder.add_edge("broaden_search", "call_model")
    builder.add_conditional_edges(
        "compute_stats",
        fan_out_skills,
        ["extract_skills", "write_brief"],
    )
    builder.add_edge("extract_skills", "merge_skills")
    builder.add_edge("merge_skills", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store or InMemoryStore(),
    )


graph = build_graph()
