# talent-market-scout
**Live App:** [talent-market-scout.streamlit.app](https://talent-market-scout-ipdjmrnksb7gomrkxanj7h.streamlit.app/)
LangGraph agent that clarifies hiring requests, fetches live Adzuna postings, and writes a traceable talent market brief. Built for technical assessment.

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
## key decisions

- **Math in Python, prose by LLM:** stats computes every number LLM only fills narrative around placeholders.
- **Two HITL pauses before fetching:** Clarify vague inputs first, then approve the search plan before calling Adzuna.
- **Pure `interrupt()` nodes:** Zero side effects before interrupt prevents duplicate run notes when LangGraph resumes.
- **Union skill counting:** Match concrete tech aliases in Python first, then union with grounded LLM skills.
- **Clean pay and title gating:** Exclude predicted salaries, normalize hourly/monthly pay, and match title phrases in order.
- **Enforced tool calls & fast fail:** Correct drifted tool arguments automatically and skip broadening if Adzuna fails.

## Features

- **Smart query intake:** Resolves India (`₹ LPA`), US (`$k/yr`), and UK (`£k/yr`) markets without mixing currencies.
- **Interactive clarification:** Pauses on generic roles or ambiguous cities and re-asks once on vague replies.
- **Editable search plan:** Lets you review and tweak titles, location, date window, and target count.
- **Auto-broadening & resilience:** Expands synonyms or scope on thin results and retries `429`/timeout errors cleanly.
- **Parallel skill extraction:** Fans out batches via LangGraph Send and merges aliases into concrete tools.
- **Evidence-backed brief:** Links every insight, confidence tag, and outlook directly to real Adzuna posting IDs.
- **Streamlit UI & CLI:** Offers live progress streaming, collapsed posting inspection, and one-click JSON/Markdown export.

## Local Setup

```bash
git clone https://github.com/bhavyanjain3004/talent-market-scout.git
cd talent-market-scout
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY (and optional GROQ_API_KEY) to .env
```

**Run Streamlit UI:**
```bash
streamlit run app.py
```

**Run CLI:**
```bash
python run_cli.py --mode clear
python run_cli.py --mode ambiguous
python run_cli.py --query "Product Manager, London" --save samples/london_pm
```
## Sample Runs

Real outputs generated via `run_cli.py --save` are in [`samples/`](https://github.com/bhavyanjain3004/talent-market-scout/tree/main/samples):

- **Clear run (`Data Analyst, Bangalore`):**
  - Brief: [Markdown](https://github.com/bhavyanjain3004/talent-market-scout/blob/main/samples/clear_bangalore_data_analyst.md) · [JSON](https://github.com/bhavyanjain3004/talent-market-scout/blob/main/samples/clear_bangalore_data_analyst.json) · [Questions](https://github.com/bhavyanjain3004/talent-market-scout/blob/main/samples/clear_bangalore_data_analyst_questions.md)
- **Ambiguous run (`Engineer, Texas` → `Software Engineer`):**
  - Brief: [Markdown](https://github.com/bhavyanjain3004/talent-market-scout/blob/main/samples/ambiguous_texas_engineer.md) · [JSON](https://github.com/bhavyanjain3004/talent-market-scout/blob/main/samples/ambiguous_texas_engineer.json) · [Clarifying Q&A](https://github.com/bhavyanjain3004/talent-market-scout/blob/main/samples/ambiguous_texas_engineer_questions.md)

## limitation
- **Truncated descriptions:** Adzuna truncates job descriptions in search responses, so skill shares represent lower bounds.
- **Non-random sample:** Adzuna returns top ranked listings (up to 250 per run), not a random sample, and total_available is a keyword upper bound.
- **Demand-side outlook proxy:** Adzuna provides open listings rather than applicant/supply data, so the hiring outlook (`Favourable` / `Competitive` / `Hard to fill`) is a demand-side proxy.
- **Supported markets:** Limited to India (`in`), United States (`us`), and United Kingdom (`gb`) currencies are never mixed or FX converted.
- **In-memory persistence:** `MemorySaver` and `InMemoryStore` live in memory per process, so restarting the server clears saved preferences and checkpoints.

## Write-Up

For a deeper look at the architecture, human-in-the-loop pauses, failure modes, and next steps, see [WRITEUP.md](https://github.com/bhavyanjain3004/talent-market-scout/blob/main/WRITEUP.md).
