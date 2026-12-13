"""Unit and cached-fixture tests for Talent Market Scout (zero live API calls)."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import uuid

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from src.graph import build_graph
from src.llm import safe_structured_call
from src.locations import mentions, resolve_country_from_text
from src.nodes.analyse import extract_skills
from src.nodes.brief import OUTLOOK_LABELS
from src.nodes.plan import review_plan
from src.report import brief_to_markdown
from src.state import BriefNarrative, HiringRequest, PostingSkillBatch, SearchPlan
from src.stats import (
    classify_count_confidence,
    compute_market_stats,
    count_skills_deterministic,
    dedupe_postings,
    filter_relevant_postings,
    format_salary,
    merge_posting_skills,
)
from src.tools.adzuna import _cache_path, _fetch_or_load, search_adzuna


class TestWordBoundariesAndStats(unittest.TestCase):
    """Verify locations, confidence, outlook, salary, dedupe, and skill union."""

    def test_mentions_and_country_resolution(self) -> None:
        self.assertFalse(mentions("United Kingdom", "in"))
        self.assertFalse(mentions("Birmingham", "in"))
        self.assertFalse(mentions("Springfield", "in"))
        self.assertIsNone(resolve_country_from_text("somewhere in Spain"))
        self.assertEqual(resolve_country_from_text("United States (us)"), "us")

    def test_classify_count_confidence(self) -> None:
        self.assertEqual(classify_count_confidence(25), "High")
        self.assertEqual(classify_count_confidence(10), "Medium")
        self.assertEqual(classify_count_confidence(8), "Low")
        self.assertEqual(classify_count_confidence(30, wide_spread=True), "Medium")
        self.assertEqual(classify_count_confidence(12, wide_spread=True), "Low")

    def test_outlook_multi_signal_rules(self) -> None:
        posts = [
            {"id": str(i), "title": "Engineer", "company": f"C{i}", "location": "TX"}
            for i in range(10)
        ]
        self.assertEqual(compute_market_stats(posts[:3], 200, "us")["outlook"], "Insufficient Data")
        self.assertEqual(compute_market_stats(posts, 600, "us")["outlook"], "Hard to fill")
        self.assertEqual(compute_market_stats(posts, 120, "us")["outlook"], "Competitive")
        self.assertEqual(compute_market_stats(posts, 20, "us")["outlook"], "Favourable")

    def test_salary_formatting_monthly_and_day_rate(self) -> None:
        self.assertEqual(format_salary(188.0, "us"), "$188k per year")
        self.assertEqual(format_salary(95.4, "gb"), "£95k per year")
        self.assertEqual(format_salary(12.8, "in"), "₹12.8L per year")
        self.assertEqual(format_salary(None, "us"), "Not disclosed")
        # India monthly 50,000 -> 6.0 LPA; UK day rate 400 -> 88.0 £k/yr
        in_posts = [{"id": "1", "title": "Analyst", "company": "A", "salary_min": 50_000, "salary_is_predicted": False}]
        gb_posts = [{"id": "2", "title": "Analyst", "company": "B", "salary_min": 400, "salary_is_predicted": False}]
        self.assertEqual(compute_market_stats(in_posts, 10, "in")["median_salary"], 6.0)
        self.assertEqual(compute_market_stats(gb_posts, 10, "gb")["median_salary"], 88.0)

    def test_dedupe_includes_created_and_skill_union(self) -> None:
        p1 = {"id": "1", "title": "Dev", "company": "A", "location": "BLR", "created": "2026-12-01"}
        p2 = {"id": "2", "title": "Dev", "company": "A", "location": "BLR", "created": "2026-12-05"}
        merged_posts, _ = dedupe_postings([p1, p2], [])
        self.assertEqual(len(merged_posts), 2)

        posts = [
            {"id": "1", "title": "Frontend", "description": "Must react to changes, excel at work, TS/SCI"},
            {"id": "2", "title": "Backend", "description": "Use postgres, psql, and Go services"},
            {"id": "3", "title": "Data", "description": "PostgreSQL and SQL pipelines"},
        ]
        counts = count_skills_deterministic(posts)
        self.assertNotIn("React", counts)
        self.assertNotIn("Excel", counts)
        self.assertEqual(counts["PostgreSQL"], 2)
        self.assertEqual(counts["Go"], 1)

        llm_batches = [{"1": ["Docker", "AI", "ML", "Rust"], "2": ["Postgres", "PostgreSQL"], "3": ["SQL"]}]
        # Add Docker to post 1 description so grounded check passes, while Rust/AI/ML must be rejected
        posts[0]["description"] += " Docker AI ML"
        top, evidence = merge_posting_skills(posts, llm_batches)
        merged = dict(top)
        self.assertEqual(merged["PostgreSQL"], 2)
        self.assertEqual(merged["Docker"], 1)
        self.assertNotIn("AI", merged)
        self.assertNotIn("ML", merged)
        self.assertNotIn("Rust", merged)
        self.assertEqual(evidence["PostgreSQL"], ["2", "3"])
        self.assertTrue(all(cnt <= len(posts) for cnt in merged.values()))

    def test_title_gate_contiguous_and_company_normalization(self) -> None:
        posts = [
            {"id": "1", "title": "Sr. Data Analyst", "company": "Magna International"},
            {"id": "2", "title": "Data Analyst", "company": "Magna International, Inc."},
            {"id": "3", "title": "Financial Controller Analyst", "company": "Other Ltd."},
        ]
        filtered = filter_relevant_postings(posts, ["Data Analyst"])
        self.assertEqual([p["id"] for p in filtered], ["1", "2"])
        st = compute_market_stats(filtered, 10, "us", raw_fetched_count=3, gate_passed_count=2)
        self.assertEqual(st["top_companies"][0], ("Magna International", 2))


class TestAdzunaSecurityAndLLMRepair(unittest.TestCase):
    """Verify API key is never leaked in errors, 429 retry, and OutputParserException repair."""

    def test_api_key_never_leaked_on_http_error(self) -> None:
        req = httpx.Request("GET", "https://api.adzuna.com/v1/api/jobs/in/search/1?app_id=id&app_key=SECRET_KEY_123")
        err_resp = httpx.Response(401, request=req)
        with tempfile.TemporaryDirectory() as tmp, \
             patch("src.tools.adzuna.CACHE_DIR", Path(tmp)), \
             patch("src.tools.adzuna.httpx.Client") as mock_client, \
             patch.dict("os.environ", {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "SECRET_KEY_123"}):
            mock_client.return_value.__enter__.return_value.get.return_value = err_resp
            _, artifact = search_adzuna.func("Engineer", "Texas", "us", 30, 50)
        joined = json.dumps(artifact)
        self.assertNotIn("SECRET_KEY_123", joined)
        self.assertNotIn("app_key", joined)
        self.assertTrue(artifact["api_failed"])

        with patch.dict("os.environ", {"ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": ""}):
            _, missing_art = search_adzuna.func("Engineer", "Texas", "us", 30, 50)
        self.assertTrue(missing_art["api_failed"])
        self.assertNotEqual(
            _cache_path("us", "Engineer", "Texas", 30, 1, "title_only"),
            _cache_path("us", "Engineer", "Texas", 30, 1, "what_or"),
        )

    def test_429_then_success_and_cache_hit(self) -> None:
        ok_resp = MagicMock(status_code=200)
        ok_resp.json.return_value = {"count": 1, "results": []}
        rate_resp = MagicMock(status_code=429)
        with tempfile.TemporaryDirectory() as tmp, \
             patch("src.tools.adzuna.CACHE_DIR", Path(tmp)), \
             patch("src.tools.adzuna.time.sleep"), \
             patch("src.tools.adzuna.httpx.Client") as mock_client:
            client = mock_client.return_value.__enter__.return_value
            client.get.side_effect = [rate_resp, ok_resp]
            data = _fetch_or_load("us", "Engineer", "Texas", 30, 1, "id", "key")
            self.assertEqual(data["count"], 1)
            self.assertEqual(client.get.call_count, 2)
            _fetch_or_load("us", "Engineer", "Texas", 30, 1, "id", "key")
            self.assertEqual(client.get.call_count, 2)

    def test_output_parser_exception_repair_and_worker_resilience(self) -> None:
        expected = HiringRequest(role="Data Analyst", location="Bangalore")
        chain = MagicMock()
        chain.invoke.side_effect = [OutputParserException("bad json"), expected]
        with patch("src.llm._build_structured_chain", return_value=chain):
            out = safe_structured_call(HiringRequest, [HumanMessage(content="Data Analyst, Bangalore")])
        self.assertEqual(out.role, "Data Analyst")

        with patch("src.nodes.analyse.safe_structured_call", side_effect=RuntimeError("boom")):
            res = extract_skills({"chunk": [{"id": "1", "title": "X", "description": "Y"}]})
        self.assertEqual(res["llm_posting_skills"], [{}])
        self.assertTrue(res["errors"])


class TestGraphFlowsAndEdgeCases(unittest.TestCase):
    """Verify clear run, unsupported location, dead API short-circuit, and no contradictions."""

    def _base_state(self, query: str) -> dict:
        return {
            "raw_query": query,
            "user_id": "u1",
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

    def test_clear_sample_does_not_pause_and_dead_api_short_circuits(self) -> None:
        req = httpx.Request("GET", "https://api.adzuna.com/v1/api/jobs/in/search/1?app_key=SECRET")
        err_resp = httpx.Response(500, request=req)
        with patch("src.nodes.intake.safe_structured_call", return_value=HiringRequest(role="Data Analyst", location="Bangalore", is_role_generic=True)), \
             patch("src.nodes.fetch.get_tool_llm") as mock_tool_llm, \
             patch("src.tools.adzuna._fetch_or_load", side_effect=httpx.HTTPStatusError("500", request=req, response=err_resp)), \
             patch.dict("os.environ", {"ADZUNA_APP_ID": "test", "ADZUNA_APP_KEY": "SECRET"}):
            mock_tool_llm.return_value.invoke.return_value = AIMessage(content="", tool_calls=[])
            g = build_graph()
            cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 2}
            r1 = g.invoke(self._base_state("Data Analyst, Bangalore"), config=cfg)
            self.assertEqual(r1["__interrupt__"][0].value["type"], "approve_plan")
            r2 = g.invoke(Command(resume=r1["__interrupt__"][0].value["plan"]), config=cfg)
            self.assertEqual(r2["retry_count"], 0)
            self.assertIn("Data source unreachable", r2["brief"]["headline"])
            self.assertNotIn("SECRET", json.dumps(r2["brief"]))

    def test_unsupported_location_and_no_case_insensitive_contradictions(self) -> None:
        with patch("src.nodes.intake.safe_structured_call", return_value=HiringRequest(role="Software Engineer", location="Berlin")), \
             patch("src.nodes.analyse.safe_structured_call", return_value=PostingSkillBatch(items=[])), \
             patch("src.nodes.brief.safe_structured_call", return_value=BriefNarrative(headline="Market Favourable", market_summary="Market is favourable.", compensation_summary="C", skills_summary="S", first_move="F")), \
             patch("src.nodes.fetch.get_tool_llm") as mock_tool_llm, \
             patch("src.tools.adzuna._fetch_or_load", return_value={"count": 60, "results": [{"id": f"b{i}", "title": "Software Engineer", "company": {"display_name": f"Co{i}"}, "location": {"display_name": "United States"}, "description": "Python"} for i in range(6)]}), \
             patch.dict("os.environ", {"ADZUNA_APP_ID": "test", "ADZUNA_APP_KEY": "test"}):
            mock_tool_llm.return_value.invoke.return_value = AIMessage(content="", tool_calls=[])
            g = build_graph()
            cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 2}
            r1 = g.invoke(self._base_state("Software Engineer, Berlin"), config=cfg)
            self.assertEqual(r1["__interrupt__"][0].value["type"], "clarify")
            r2 = g.invoke(Command(resume={"location": "United States (us)"}), config=cfg)
            plan = r2["__interrupt__"][0].value["plan"]
            self.assertEqual(plan["location"], "United States")
            r3 = g.invoke(Command(resume=plan), config=cfg)
            brief = r3["brief"]
            outlook = brief["stats"]["outlook"]
            for field in ("headline", "market_summary", "compensation_summary", "skills_summary", "first_move"):
                for label in OUTLOOK_LABELS:
                    if label.lower() != outlook.lower():
                        self.assertNotIn(label.lower(), brief[field].lower())
            self.assertIn("Narrative contained competing outlook wording", "\n".join(brief["run_notes"]))
            md = brief_to_markdown(brief, plan)
            self.assertIn("## Insights", md)

    def test_plan_edit_reresolves_country_and_catches_validation_error(self) -> None:
        orig = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
        with patch("src.nodes.plan.interrupt", return_value={"title_variants": ["Data Analyst"], "location": "London", "country_code": "in", "max_days_old": 30, "target_count": 50}):
            res = review_plan({"search_plan": orig, "skip_plan_review": False})
        self.assertEqual(res["search_plan"].country_code, "gb")

        with patch("src.nodes.plan.interrupt", return_value={"title_variants": ["Data Analyst"], "location": "London", "country_code": "in", "max_days_old": 999, "target_count": 50}):
            bad = review_plan({"search_plan": orig, "skip_plan_review": False})
        self.assertIn("Invalid plan edit ignored", bad["run_notes"][0])


if __name__ == "__main__":
    unittest.main()
