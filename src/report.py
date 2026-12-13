"""Markdown report formatting shared by the CLI and Streamlit UI."""

from typing import Any

from src.stats import format_salary


def brief_to_markdown(brief: dict[str, Any], plan: dict[str, Any] | None = None) -> str:
    """Format a complete MarketBrief dictionary as Markdown for CLI and UI export."""
    stats = brief["stats"]
    med = format_salary(stats.get("median_salary"), stats["country_code"])
    insights_md = "\n".join(
        f"- **{ins['title']}** ({ins['confidence']} · {ins['n_postings']} postings): "
        f"{ins['text']} (Evidence: {', '.join(ins.get('evidence_ids', [])) or 'N/A'})"
        for ins in brief.get("insights", [])
    )
    skills_md = ", ".join(f"{n} ({c})" for n, c in brief.get("top_skills", [])[:8]) or "N/A"
    employers_md = ", ".join(f"{n} ({c})" for n, c in stats.get("top_companies", [])) or "N/A"
    notes_md = "\n".join(f"- {note}" for note in brief.get("run_notes", []))
    query_line = (
        f"{', '.join(plan['title_variants'])}, {plan['location']} ({plan['country_code'].upper()})"
        if plan
        else "N/A"
    )
    return (
        f"# {brief['headline']}\n\n"
        f"**Outlook:** {stats['outlook']} — {stats.get('outlook_reason', '')}\n"
        f"**Query:** {query_line}\n\n"
        f"## Summary\n{brief['market_summary']}\n\n"
        f"## Insights\n{insights_md or 'No insights available.'}\n\n"
        f"## Compensation\n{brief['compensation_summary']}\n"
        f"- Median: {med} ({stats.get('salary_confidence', 'Low')} · {stats['disclosed_count']} postings)\n"
        f"- Band (IQR): {brief.get('salary_band', stats['iqr_range'])}\n\n"
        f"## Recommendations\n"
        f"- **Suggested Job Title:** {brief.get('suggested_title', 'N/A')}\n"
        f"- **Salary Band:** {brief.get('salary_band', 'N/A')}\n"
        f"- **Skills to Lead With:** {', '.join(brief.get('lead_skills', [])) or 'N/A'}\n"
        f"- **First Move:** {brief['first_move']}\n\n"
        f"## Top Employers & Skills\n"
        f"- **Employers:** {employers_md}\n"
        f"- **Skills:** {skills_md}\n\n"
        f"## Run Notes\n{notes_md}\n"
    )
