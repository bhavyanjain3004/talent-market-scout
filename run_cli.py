"""CLI runner for clear, ambiguous, and edge-case Talent Market Scout runs."""

import argparse
import json
from pathlib import Path
from typing import Any
import uuid

from dotenv import load_dotenv
from langgraph.types import Command

from src.config import CACHE_DIR, SKILL_MAX_CONCURRENCY
from src.graph import build_graph
from src.report import brief_to_markdown

load_dotenv()

PRESET_QUERIES = {
    "clear": "Data Analyst, Bangalore",
    "ambiguous": "Engineer, Texas",
    "edge": "Nurse, Manchester",
}


def _prompt_interrupt(payload: dict[str, Any], qa_log: list[dict[str, Any]]) -> Any:
    """Handle Pause 1 (clarify) and Pause 2 (approve_plan) interactively in CLI."""
    kind = payload.get("type")
    if kind == "clarify":
        answers: dict[str, str] = {}
        for q in payload.get("questions", []):
            print(f"\n[Clarify] {q['q']}")
            print("Options:", " | ".join(q["options"]))
            ans = input("Your answer (or 'skip'): ").strip()
            answers[q["id"]] = ans
            qa_log.append({"q": q["q"], "options": q["options"], "answer": ans})
        return answers

    if kind == "approve_plan":
        plan = dict(payload["plan"])
        print("\n[Review Plan]", json.dumps(plan, indent=2))
        choice = input("Press Enter to approve, or type 'edit' to modify: ").strip().lower()
        if choice == "edit":
            titles = input(f"Title variants (comma-sep) [{', '.join(plan['title_variants'])}]: ").strip()
            if titles:
                plan["title_variants"] = [t.strip() for t in titles.split(",") if t.strip()][:5]
            loc = input(f"Location [{plan['location']}]: ").strip()
            if loc:
                plan["location"] = loc
        return plan
    return {}


def run_scout(query: str, skip_plan: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one full Talent Market Scout run with HITL interrupts."""
    scout = build_graph()
    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "max_concurrency": SKILL_MAX_CONCURRENCY,
    }
    initial_state: dict[str, Any] = {
        "raw_query": query,
        "user_id": "cli_user",
        "skip_plan_review": skip_plan,
        "postings": [],
        "raw_fetched_count": 0,
        "gate_passed_count": 0,
        "total_available": 0,
        "retry_count": 0,
        "api_failed": False,
        "llm_posting_skills": [],
        "clarify_history": [],
        "run_notes": [],
        "errors": [],
    }
    qa_log: list[dict[str, Any]] = []
    result = scout.invoke(initial_state, config=config)
    while "__interrupt__" in result:
        intr = result["__interrupt__"][0].value
        resume_val = _prompt_interrupt(intr, qa_log)
        result = scout.invoke(Command(resume=resume_val), config=config)

    return result, qa_log


def _save_outputs(prefix: str, state: dict[str, Any], qa_log: list[dict[str, Any]]) -> None:
    """Save brief.json, brief.md, and questions.md from a real CLI run."""
    base = Path(prefix)
    base.parent.mkdir(parents=True, exist_ok=True)
    brief = state.get("brief", {})
    plan = state.get("search_plan")
    plan_dict = plan.model_dump() if plan else None
    Path(f"{prefix}.json").write_text(json.dumps(brief, indent=2), encoding="utf-8")
    Path(f"{prefix}.md").write_text(brief_to_markdown(brief, plan_dict), encoding="utf-8")
    q_lines = ["# Clarifying Questions & Answers\n"]
    if not qa_log:
        q_lines.append("None (clear request — skipped Pause 1).")
    for idx, qa in enumerate(qa_log, start=1):
        q_lines.append(f"{idx}. **Q:** {qa['q']}\n   - Options: {', '.join(qa['options'])}\n   - Answer: `{qa['answer']}`")
    Path(f"{prefix}_questions.md").write_text("\n".join(q_lines) + "\n", encoding="utf-8")


def main() -> None:
    """Parse CLI arguments and print or save the resulting MarketBrief."""
    parser = argparse.ArgumentParser(description="Talent Market Scout CLI")
    parser.add_argument("--mode", choices=["clear", "ambiguous", "edge"], default="clear")
    parser.add_argument("--query", type=str, help="Custom role and location query.")
    parser.add_argument("--skip-plan", action="store_true", help="Skip Pause 2 plan review.")
    parser.add_argument("--save", type=str, help="Output file prefix (writes .json, .md, _questions.md).")
    args = parser.parse_args()
    if args.save and CACHE_DIR.exists():
        for cached in CACHE_DIR.glob("*.json"):
            cached.unlink()
    query = args.query or PRESET_QUERIES[args.mode]
    print(f"Scouting: {query}")
    final_state, qa_log = run_scout(query, skip_plan=args.skip_plan)
    if args.save:
        _save_outputs(args.save, final_state, qa_log)
        print(f"Saved outputs with prefix '{args.save}'.")
    else:
        print("\n=== MARKET BRIEF ===")
        print(json.dumps(final_state.get("brief", {}), indent=2))


if __name__ == "__main__":
    main()
