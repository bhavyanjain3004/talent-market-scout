"""Talent Market Scout Streamlit UI matching the 7-screen final design."""

import base64
import html
import json
import os
from pathlib import Path
from typing import Any
import uuid

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import ValidationError
import streamlit as st

from src.config import COUNTRY_CONFIGS, MAX_SESSION_RUNS, SKILL_MAX_CONCURRENCY
from src.graph import build_graph
from src.locations import resolve_country_from_text
from src.report import brief_to_markdown
from src.state import SearchPlan
from src.stats import classify_count_confidence, format_salary

load_dotenv()
try:
    for _k in ("GOOGLE_API_KEY", "GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "LLM_MODEL"):
        if not os.getenv(_k) and _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

ASSETS_BG = Path(__file__).resolve().parent / "assets" / "landing_bg.png"

CONF_BADGE = {
    "High": ("#dcfce7", "#166534"),
    "Medium": ("#fef3c7", "#92400e"),
    "Low": ("#fee2e2", "#b91c1c"),
}

BRAND_SVG = """
<svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect width="28" height="28" rx="8" fill="#5046e5"/>
  <rect x="7" y="15" width="3" height="6" rx="1.2" fill="white"/>
  <rect x="12.5" y="11" width="3" height="10" rx="1.2" fill="white"/>
  <rect x="18" y="7" width="3" height="14" rx="1.2" fill="white"/>
</svg>
"""


def _bg_uri() -> str:
    """Return base64 data URI for landing_bg.png if available."""
    if not ASSETS_BG.exists():
        return ""
    return f"data:image/png;base64,{base64.b64encode(ASSETS_BG.read_bytes()).decode('ascii')}"


def _inject_styles(is_landing: bool) -> None:
    """Apply landing hero or clean light chat surface CSS."""
    uri = _bg_uri()
    app_bg = (
        f".stApp {{ background: url('{uri}') center/cover fixed no-repeat; }}"
        if is_landing and uri
        else (
            ".stApp { background: linear-gradient(180deg, #6b9fd4 0%, #9dc3e8 48%, #e3d5e8 78%, #f2d5e2 100%); }"
            if is_landing
            else ".stApp { background-color: #f8f9fc; }"
        )
    )
    form_css = (
        """
        div[data-testid="stForm"] {
            background: #ffffff; border-radius: 20px; padding: 18px 20px 14px 20px;
            border: 1px solid rgba(255,255,255,0.9);
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.14);
            max-width: 600px; margin: 0 auto 18px auto;
        }
        div[data-testid="stForm"] div[data-baseweb="input"],
        div[data-testid="stForm"] div[data-baseweb="base-input"],
        div[data-testid="stForm"] div[data-testid="stTextInputRootElement"] > div {
            border: none !important; background: transparent !important; box-shadow: none !important;
        }
        div[data-testid="stForm"] input {
            font-size: 0.96rem !important; color: #334155 !important;
        }
        """
        if is_landing
        else """
        div[data-testid="stForm"] {
            background: #ffffff; border: 1px solid #e2e8f0; border-radius: 20px;
            padding: 24px 26px; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        }
        """
    )

    st.markdown(
        f"""
        <style>
        {app_bg}
        header[data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stToolbar"] {{ display: none; }}
        .block-container {{ max-width: 780px; padding-top: 1.2rem; padding-bottom: 5rem; }}
        .nav-bar {{
            display: flex; align-items: center; gap: 10px;
            padding-bottom: 14px; margin-bottom: 1.5rem;
            border-bottom: {"none" if is_landing else "1px solid #e2e8f0"};
            color: {"#ffffff" if is_landing else "#1e1b4b"};
            font-weight: 700; font-size: 1rem;
        }}
        .hero-title {{
            text-align: center; font-size: 3.4rem; font-weight: 700; color: #ffffff;
            letter-spacing: -0.03em; margin-top: 3.2rem; margin-bottom: 0.45rem;
            line-height: 1.1; white-space: nowrap;
            text-shadow: 0 2px 16px rgba(15, 23, 42, 0.16);
        }}
        .hero-title em {{
            font-family: 'Georgia', 'Times New Roman', serif;
            font-style: italic; font-weight: 400; padding: 0 2px;
        }}
        .hero-sub {{
            text-align: center; color: rgba(255,255,255,0.95); font-size: 0.98rem;
            font-weight: 400; margin: 0 auto 1.8rem auto;
            text-shadow: 0 1px 8px rgba(15, 23, 42, 0.16);
        }}
        .user-pill {{
            background: #eef0fb; color: #1e1b4b; padding: 9px 18px;
            border-radius: 999px; display: inline-block; float: right;
            margin: 6px 0 14px 0; font-size: 0.92rem; font-weight: 500;
        }}
        .clear-fix {{ clear: both; }}
        .scout-card {{
            background: #ffffff; border: 1px solid #e2e8f0; border-radius: 18px;
            padding: 20px 22px; margin: 12px 0; color: #1e1b4b;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        }}
        .kpi-label {{
            font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em;
            color: #64748b; text-transform: uppercase; margin-bottom: 4px;
        }}
        .kpi-val {{ font-size: 1.75rem; font-weight: 700; color: #1e1b4b; line-height: 1.2; }}
        .badge {{
            display: inline-block; padding: 2px 10px; border-radius: 999px;
            font-size: 0.76rem; font-weight: 600; margin-top: 6px;
        }}
        .plan-pill {{
            display: inline-block; background: #5046e5; color: #ffffff;
            padding: 4px 12px; border-radius: 999px; font-size: 0.8rem;
            font-weight: 600; margin: 0 6px 8px 0;
        }}
        .plan-step {{
            display: flex; align-items: flex-start; gap: 12px; padding: 10px 0;
        }}
        .step-num {{
            width: 24px; height: 24px; border-radius: 999px; border: 1px solid #cbd5e1;
            color: #475569; font-size: 0.78rem; font-weight: 600;
            display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
        }}
        .skill-row {{
            display: flex; justify-content: space-between; align-items: center;
            padding: 9px 0; border-top: 1px solid #f1f5f9;
        }}
        .skill-row:first-of-type {{ border-top: none; }}
        .employer-chip {{
            display: inline-block; padding: 4px 12px; border-radius: 999px;
            border: 1px solid #e2e8f0; background: #ffffff; color: #334155;
            font-size: 0.8rem; margin: 4px 6px 0 0;
        }}
        .footer-note {{
            text-align: center; color: {"rgba(255,255,255,0.9)" if is_landing else "#64748b"};
            font-size: 0.8rem; margin-top: 2.2rem;
        }}
        {form_css}
        .stButton > button, .stDownloadButton > button,
        div[data-testid="stFormSubmitButton"] > button {{
            border-radius: 999px !important; border: 1px solid #e2e8f0 !important;
            background: #ffffff; color: #1e1b4b; font-size: 0.86rem; font-weight: 500;
        }}
        .stButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button[kind="primary"] {{
            background-color: {"#111827" if is_landing else "#5046e5"} !important;
            border-color: {"#111827" if is_landing else "#5046e5"} !important;
            color: #ffffff !important; font-weight: 600;
        }}
        div[data-testid="stChatInput"] {{
            border-radius: 999px !important; border: 1px solid #e2e8f0 !important; background: #ffffff !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session() -> None:
    """Initialize LangGraph instance, thread_id, and UI state."""
    defaults: dict[str, Any] = {
        "thread_id": str(uuid.uuid4()),
        "scout_graph": None,
        "chat_log": [],
        "pending_interrupt": None,
        "final_brief": None,
        "final_plan": None,
        "final_postings": [],
        "clarify_round_ui": 0,
        "editing_plan": False,
        "run_count": 0,
        "ui_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if st.session_state.scout_graph is None:
        st.session_state.scout_graph = build_graph(
            checkpointer=MemorySaver(), store=InMemoryStore()
        )


def _run_or_resume(payload: dict[str, Any] | Command, stream_status: Any = None) -> None:
    """Invoke or stream the LangGraph workflow with safe error handling."""
    cfg = {
        "configurable": {"thread_id": st.session_state.thread_id},
        "max_concurrency": SKILL_MAX_CONCURRENCY,
    }
    st.session_state.ui_error = None
    try:
        if stream_status is not None:
            step_labels = {
                "call_model": "Querying Adzuna API...",
                "tools": "Fetching job listings...",
                "collect_postings": "Deduplicating & filtering titles...",
                "compute_stats": "Computing pay bands & outlook...",
                "extract_skills": "Extracting concrete skills...",
                "merge_skills": "Merging canonical skills...",
                "write_brief": "Assembling market brief...",
            }
            for update in st.session_state.scout_graph.stream(
                payload, config=cfg, stream_mode="updates"
            ):
                for node_name in update:
                    if node_name in step_labels:
                        stream_status.write(f"✓ {step_labels[node_name]}")
            snap = st.session_state.scout_graph.get_state(cfg)
            result = snap.values
            interrupts = [t.interrupts[0] for t in snap.tasks if t.interrupts]
        else:
            result = st.session_state.scout_graph.invoke(payload, config=cfg)
            interrupts = result.get("__interrupt__", [])
    except Exception as exc:
        st.session_state.ui_error = f"Run failed: {type(exc).__name__}. Please check your API keys and retry."
        return

    if interrupts:
        st.session_state.pending_interrupt = interrupts[0].value
        st.session_state.final_brief = None
    else:
        st.session_state.pending_interrupt = None
        st.session_state.final_brief = result.get("brief")
        plan = result.get("search_plan")
        st.session_state.final_plan = plan.model_dump() if plan else None
        st.session_state.final_postings = result.get("postings", [])


def _start_query(query: str) -> None:
    """Start a new scouting thread for a user query (enforcing session run cap)."""
    if st.session_state.run_count >= MAX_SESSION_RUNS:
        st.session_state.ui_error = f"Session limit reached ({MAX_SESSION_RUNS} runs). Refresh the page to start a new session."
        return
    st.session_state.run_count += 1
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat_log = [{"role": "user", "text": query}]
    st.session_state.final_brief = None
    st.session_state.final_plan = None
    st.session_state.final_postings = []
    st.session_state.pending_interrupt = None
    st.session_state.clarify_round_ui = 0
    st.session_state.editing_plan = False
    _run_or_resume(
        {
            "raw_query": query,
            "user_id": "streamlit_user",
            "skip_plan_review": False,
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
    )


def _render_landing() -> None:
    """Render Screen 1: Hero landing page with search card and quick-start chips."""
    st.markdown(
        '<div class="hero-title">Scout <em>any</em> job market.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-sub">Live openings, salary ranges and in-demand skills for any role, in any city.</div>',
        unsafe_allow_html=True,
    )
    with st.form("landing_form", border=False):
        c1, c2 = st.columns([8, 1])
        query = c1.text_input(
            "Query",
            placeholder="Try 'Data Analyst, Bangalore'",
            autocomplete="off",
            label_visibility="collapsed",
        )
        if c2.form_submit_button("↑", type="primary", use_container_width=True) and query.strip():
            _start_query(query.strip())
            st.rerun()


def _render_clarify_form(intr: dict[str, Any]) -> None:
    """Render Screens 3-4: Clarify or Re-ask card."""
    questions = intr.get("questions", [])
    is_reask = st.session_state.clarify_round_ui > 0
    msg = (
        "No problem. To keep the brief useful, I need one clear choice."
        if is_reask
        else "Yes, let's build the brief. A few quick questions so it fits what you need:"
    )
    st.markdown(msg)

    with st.form("clarify_form"):
        selections: dict[str, str] = {}
        overrides: dict[str, str] = {}
        for q in questions:
            qid = q["id"]
            st.markdown(f"**{q['q']}**")
            if is_reask:
                picked = st.radio(
                    q["q"],
                    options=q["options"],
                    key=f"radio_{qid}_{st.session_state.clarify_round_ui}",
                    label_visibility="collapsed",
                )
            else:
                picked = st.pills(
                    q["q"],
                    options=q["options"],
                    default=q.get("default"),
                    key=f"pill_{qid}_{st.session_state.clarify_round_ui}",
                    label_visibility="collapsed",
                )
            custom = st.text_input(
                "Or write your own answer...",
                key=f"custom_{qid}_{st.session_state.clarify_round_ui}",
                placeholder="Or write your own answer...",
                autocomplete="off",
                label_visibility="collapsed",
            )
            selections[qid] = picked or ""
            overrides[qid] = custom.strip()

        c1, c2 = st.columns([2, 1])
        skip = c1.form_submit_button("Skip, let agent assume")
        cont = c2.form_submit_button("Continue", type="primary", use_container_width=True)
        if cont:
            answers = {q["id"]: (overrides[q["id"]] or selections[q["id"]]) for q in questions}
            st.session_state.chat_log.append(
                {"role": "user", "text": ", ".join(v for v in answers.values() if v) or "Continue"}
            )
            st.session_state.clarify_round_ui += 1
            _run_or_resume(Command(resume=answers))
            st.rerun()
        elif skip:
            st.session_state.chat_log.append({"role": "user", "text": "Skip, let agent assume"})
            _run_or_resume(Command(resume={"_skip": "true"}))
            st.rerun()


def _render_plan_card(intr: dict[str, Any]) -> None:
    """Render Screens 5-6: Plan preview/edit card and progress stepper."""
    plan = intr["plan"]
    cfg = COUNTRY_CONFIGS[plan["country_code"]]
    st.markdown("Here's my plan for the brief. Check it, then I'll start.")

    with st.form("plan_form"):
        pills = "".join(
            f'<span class="plan-pill">✓ {html.escape(str(t))}</span>'
            for t in [plan["title_variants"][0], plan["location"], cfg["name"], f"Last {plan['max_days_old']}d"]
        )
        st.markdown(pills, unsafe_allow_html=True)

        if st.session_state.editing_plan:
            titles_str = st.text_input(
                "Job titles",
                value=", ".join(plan["title_variants"]),
                autocomplete="organization-title",
            )
            location = st.text_input(
                "Location", value=plan["location"], autocomplete="address-level1"
            )
            c1, c2 = st.columns(2)
            days = int(c1.number_input("Days posted", 1, 90, int(plan["max_days_old"])))
            target = int(c2.number_input("Target postings", 10, 500, int(plan["target_count"]), step=10))
        else:
            titles_str = ", ".join(plan["title_variants"])
            location = plan["location"]
            days = int(plan["max_days_old"])
            target = int(plan["target_count"])
            steps_html = "".join(
                f'<div class="plan-step"><span class="step-num">{i}</span>'
                f'<div><strong>{title}</strong><br/><span style="color:#64748b; font-size:0.86rem;">{desc}</span></div></div>'
                for i, title, desc in [
                    (1, "Collect listings", f"Adzuna, {html.escape(plan['location'])}, last {days} days, target {target}"),
                    (2, "Normalise salaries", f"Convert to {html.escape(cfg['salary_unit'])} and remove predicted/outliers"),
                    (3, "Map demand", "Openings, top hiring employers, and top skills"),
                    (4, "Score confidence", "Rate each finding High, Medium or Low by sample size"),
                ]
            )
            st.markdown(steps_html, unsafe_allow_html=True)

        _, b1, b2 = st.columns([2, 1.1, 1.3])
        edit_btn = b1.form_submit_button("Done" if st.session_state.editing_plan else "Edit plan")
        start_btn = b2.form_submit_button("Start scouting", type="primary", use_container_width=True)

        if edit_btn:
            st.session_state.editing_plan = not st.session_state.editing_plan
            st.rerun()
        if start_btn:
            variants = [t.strip() for t in titles_str.split(",") if t.strip()][:5]
            loc_clean = location.strip() or plan["location"]
            cc = resolve_country_from_text(loc_clean) or plan["country_code"]
            try:
                updated = SearchPlan(
                    title_variants=variants or plan["title_variants"],
                    location=loc_clean,
                    country_code=cc,
                    max_days_old=days,
                    target_count=target,
                )
            except ValidationError as exc:
                st.error(f"Invalid plan input: {exc}")
                return
            st.session_state.chat_log.append({"role": "user", "text": "Start scouting"})
            with st.status("Scouting now. This usually takes under a minute.", expanded=True) as status:
                _run_or_resume(Command(resume=updated.model_dump()), stream_status=status)
                status.update(label="Brief ready", state="complete", expanded=False)
            st.rerun()


def _evidence_links(items: list[dict[str, str]]) -> str:
    """Format clickable Adzuna evidence links from stats evidence items."""
    links = [
        f'<a href="{html.escape(it["redirect_url"])}" target="_blank" style="color:#4f46e5; text-decoration:none;">#{html.escape(it["id"])}</a>'
        if it.get("redirect_url")
        else f'#{html.escape(it["id"])}'
        for it in items[:4]
        if it.get("id")
    ]
    return f'<div style="font-size:0.75rem; color:#64748b; margin-top:6px;">Evidence: {", ".join(links)}</div>' if links else ""


def _render_brief(brief: dict[str, Any], plan: dict[str, Any] | None) -> None:
    """Render Screen 7: 3 KPI cards, Recommendations, Employers, Top Skills, Postings, Run notes."""
    stats = brief["stats"]
    cc = stats["country_code"]
    demand_conf = classify_count_confidence(stats["n_postings"])
    d_bg, d_fg = CONF_BADGE.get(demand_conf, ("#dcfce7", "#166534"))
    s_conf = stats.get("salary_confidence", "Low")
    s_bg, s_fg = CONF_BADGE.get(s_conf, ("#fee2e2", "#b91c1c"))
    med_str = format_salary(stats.get("median_salary"), cc)
    st.markdown(f"**{html.escape(brief['headline'])}**  \n{html.escape(brief['market_summary'])}")

    k1, k2, k3 = st.columns(3)
    k1.markdown(
        f'<div class="scout-card"><div class="kpi-label">OPEN ROLES</div>'
        f'<div class="kpi-val">{stats["total_available"]:,}</div>'
        f'<div style="font-size:0.78rem; color:#64748b; margin-top:2px;">{stats["n_postings"]} analysed · {stats.get("title_gate_pct", 100.0)}% title match</div>'
        f'<span class="badge" style="background:{d_bg}; color:{d_fg};">{demand_conf}</span>'
        f'{_evidence_links(stats.get("demand_evidence", []))}</div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="scout-card"><div class="kpi-label">MEDIAN SALARY</div>'
        f'<div class="kpi-val" style="font-size:1.45rem;">{html.escape(med_str)}</div>'
        f'<div style="font-size:0.78rem; color:#64748b; margin-top:2px;">based on {stats["disclosed_count"]} postings ({stats["disclosure_pct"]}%)</div>'
        f'<span class="badge" style="background:{s_bg}; color:{s_fg};">{s_conf}</span>'
        f'{_evidence_links(stats.get("salary_evidence", []))}</div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="scout-card"><div class="kpi-label">HIRING OUTLOOK</div>'
        f'<div class="kpi-val" style="font-size:1.35rem; padding-top:4px;">{html.escape(stats["outlook"])}</div>'
        f'<div style="font-size:0.8rem; color:#475569; margin-top:6px;">{html.escape(stats.get("outlook_reason", ""))}</div></div>',
        unsafe_allow_html=True,
    )

    lead_pills = "".join(
        f'<span class="employer-chip">{html.escape(s)}</span>'
        for s in brief.get("lead_skills", [])
    ) or '<span style="color:#64748b;">N/A</span>'
    st.markdown(
        f'<div class="scout-card"><div class="kpi-label">RECOMMENDATIONS</div>'
        f'<div style="display:grid; grid-template-columns:1fr 1fr; gap:14px; margin:10px 0;">'
        f'<div><div style="font-size:0.78rem; color:#64748b;">Suggested job title</div>'
        f'<div style="font-weight:600;">{html.escape(brief.get("suggested_title", ""))}</div></div>'
        f'<div><div style="font-size:0.78rem; color:#64748b;">Salary band (IQR)</div>'
        f'<div style="font-weight:600;">{html.escape(brief.get("salary_band", stats["iqr_range"]))}</div></div></div>'
        f'<div style="font-size:0.78rem; color:#64748b;">Skills to lead with</div>'
        f'<div style="margin-bottom:10px;">{lead_pills}</div>'
        f'<div style="font-size:0.88rem; color:#334155;">{html.escape(brief["first_move"])}</div></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    employers = "".join(
        f'<span class="employer-chip">{html.escape(name)} ({cnt})</span>'
        for name, cnt in stats.get("top_companies", [])
    ) or '<span style="color:#64748b;">No employer names disclosed</span>'
    left.markdown(
        f'<div class="scout-card"><div class="kpi-label">TOP EMPLOYERS</div>'
        f'<div style="margin-top:8px;">{employers}</div></div>',
        unsafe_allow_html=True,
    )

    n_posts = max(1, stats["n_postings"])
    skills_rows = []
    for name, cnt in brief.get("top_skills", [])[:5]:
        assert cnt <= n_posts, f"Skill count {cnt} exceeded n_postings {n_posts}"
        sk_conf = classify_count_confidence(cnt)
        sk_bg, sk_fg = CONF_BADGE.get(sk_conf, ("#fee2e2", "#b91c1c"))
        pct = round(cnt / n_posts * 100)
        skills_rows.append(
            f'<div class="skill-row"><span><strong>{html.escape(name)}</strong> '
            f'<span style="color:#64748b; font-size:0.84rem;">· {cnt} postings ({pct}%)</span></span>'
            f'<span class="badge" style="background:{sk_bg}; color:{sk_fg}; margin-top:0;">{sk_conf}</span></div>'
        )
    skills_html = "".join(skills_rows) or '<span style="color:#64748b;">No skills extracted</span>'
    right.markdown(
        f'<div class="scout-card"><div style="display:flex; justify-content:space-between;">'
        f'<span class="kpi-label">TOP SKILLS</span><span class="kpi-label">CONFIDENCE</span></div>'
        f'{skills_html}</div>',
        unsafe_allow_html=True,
    )

    postings = st.session_state.get("final_postings", [])
    if postings and st.toggle(f"Postings analysed ({len(postings)})", value=False):
        rows = []
        for p in postings:
            pay = "Not disclosed"
            if not p.get("salary_is_predicted") and (p.get("salary_min") or p.get("salary_max")):
                s_min = p.get("salary_min") or p.get("salary_max")
                s_max = p.get("salary_max") or p.get("salary_min")
                pay = f"{s_min:,.0f}–{s_max:,.0f} {stats['currency']}"
            url = p.get("redirect_url", "")
            title_html = f'<a href="{html.escape(url)}" target="_blank">{html.escape(p.get("title", ""))}</a>' if url else html.escape(p.get("title", ""))
            rows.append(f'<div class="skill-row"><span>{title_html} · <span style="color:#64748b;">{html.escape(p.get("company", ""))}</span></span><span style="font-size:0.82rem; color:#334155;">{pay}</span></div>')
        st.markdown('<div class="scout-card">' + "".join(rows) + "</div>", unsafe_allow_html=True)

    if st.toggle("Run notes", value=False):
        notes_html: list[str] = []
        if plan:
            q_str = html.escape(f"{', '.join(plan['title_variants'])} — {plan['location']} ({plan['country_code'].upper()})")
            notes_html.append(f"<b>Query:</b> {q_str}")
        notes_html.append(f"<b>Sample:</b> {stats['n_postings']} analysed of {stats['total_available']} found")
        if brief.get("evidence_posting_ids"):
            ev_str = html.escape(", ".join(brief["evidence_posting_ids"]))
            notes_html.append(f"<b>Evidence IDs:</b> <code>{ev_str}</code>")
        notes_html.extend(f"• {html.escape(note)}" for note in brief.get("run_notes", []))
        st.markdown(
            '<div class="scout-card" style="font-size:0.88rem; line-height:1.7;">'
            + "<br/>".join(notes_html)
            + "</div>",
            unsafe_allow_html=True,
        )

    _, d1, d2 = st.columns([2.2, 1.1, 1.3])
    d1.download_button("Download JSON", json.dumps(brief, indent=2), "market_brief.json", "application/json")
    d2.download_button("Download brief", brief_to_markdown(brief, plan), "market_brief.md", "text/markdown", type="primary")


def main() -> None:
    """Render the Talent Market Scout Streamlit application."""
    st.set_page_config(page_title="Talent Market Scout", page_icon="📊", layout="centered")
    _init_session()
    is_landing = not st.session_state.chat_log
    _inject_styles(is_landing)

    st.markdown(
        f'<div class="nav-bar">{BRAND_SVG}<span>Talent Market Scout</span></div>',
        unsafe_allow_html=True,
    )

    if is_landing:
        _render_landing()
    else:
        for entry in st.session_state.chat_log:
            st.markdown(
                f'<div class="user-pill">{html.escape(entry["text"])}</div><div class="clear-fix"></div>',
                unsafe_allow_html=True,
            )
        if st.session_state.ui_error:
            st.error(st.session_state.ui_error)

        intr = st.session_state.pending_interrupt
        if intr and intr.get("type") == "clarify":
            _render_clarify_form(intr)
        elif intr and intr.get("type") == "approve_plan":
            _render_plan_card(intr)
        elif st.session_state.final_brief:
            _render_brief(st.session_state.final_brief, st.session_state.final_plan)

        follow_up = st.chat_input("Scout another role and city...")
        if follow_up and follow_up.strip():
            _start_query(follow_up.strip())
            st.rerun()

    st.markdown(
        '<div class="footer-note">Jobs data by <a href="https://www.adzuna.com" target="_blank" style="color:inherit;">Adzuna</a></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
