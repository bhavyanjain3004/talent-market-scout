# talent-market-scout
LangGraph agent that clarifies hiring requests, fetches live Adzuna postings, and writes a traceable talent market brief. Built for Joveo's AI Enablement technical assessment.

## Architecture

```mermaid
flowchart TD
    START([START]) --> intake["intake_node (src/nodes/intake.py)"]
    intake -->|clarification needed| clarify["clarify_user - Pause 1 (src/nodes/clarify.py)"]
    intake -->|clear request| plan["build_plan (src/nodes/plan.py)"]
    clarify -->|vague and fewer than 2 rounds| clarify
    clarify -->|resolved or skipped| plan
    plan --> review["review_plan - Pause 2 (src/nodes/plan.py)"]
    review --> call_model["call model and bind search_adzuna tool"]
    call_model -->|tool calls| tools["ToolNode (src/tools/adzuna.py)"]
    tools --> collect["collect_postings (src/nodes/fetch.py)"]
    call_model -->|no tool calls| collect
    collect -->|API failed| stats["compute_stats (src/nodes/analyse.py)"]
    collect -->|fewer than 25 postings and retries under 2| broaden["broaden_search (src/nodes/fetch.py)"]
    broaden --> call_model
    collect -->|at least 25 postings or retries exhausted| stats
    stats -->|fewer than 5 postings| brief["write_brief (src/nodes/brief.py)"]
    stats -->|at least 5 postings; extract skills in parallel batches of 40| extract["extract_skills (src/nodes/analyse.py)"]
    extract --> merge["merge_skills (src/nodes/analyse.py)"]
    merge --> brief
    brief --> END([END])
```
