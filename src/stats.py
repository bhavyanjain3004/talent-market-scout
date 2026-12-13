"""Pure Python deterministic market statistics, deduplication, and skill merging."""

from collections import Counter
import math
import re
from typing import Any

from src.config import (
    COUNT_CONFIDENCE_RULES,
    COUNTRY_CONFIGS,
    CountryCode,
    IQR_SPREAD_RATIO_LIMIT,
    MIN_BRIEF_POSTINGS,
    SKILL_ALIASES,
)

STOP_TOKENS = frozenset(
    {
        "and",
        "or",
        "the",
        "in",
        "of",
        "for",
        "a",
        "an",
        "to",
        "with",
        "at",
        "by",
        "senior",
        "sr",
        "junior",
        "jr",
        "lead",
        "staff",
        "principal",
        "mid",
        "entry",
        "level",
        "i",
        "ii",
        "iii",
    }
)

CASE_SENSITIVE_ALIASES = frozenset({"go", "r", "c", "excel", "react", "spark", "node", "ts"})

GENERIC_SKILL_BLOCKLIST = frozenset(
    {"ai", "ml", "analytics", "cloud", "data", "machine learning", "artificial intelligence"}
)

COMPANY_SUFFIX_RE = re.compile(
    r"(?:,?\s+\b(?:inc|ltd|limited|pvt|llc|llp|corp|corporation|co|gmbh)\b\.?)+$",
    re.IGNORECASE,
)


def _ordered_tokens(text: str) -> list[str]:
    """Extract ordered lowercase tokens, normalizing 'engineering' -> 'engineer'."""
    cleaned = "".join(ch if ch.isalnum() else " " for ch in text.lower())
    tokens: list[str] = []
    for tok in cleaned.split():
        if not tok or tok in STOP_TOKENS:
            continue
        tokens.append("engineer" if tok == "engineering" else tok)
    return tokens


def _normalize_company(name: str) -> str:
    """Strip corporate suffixes and trailing punctuation for employer grouping."""
    cleaned = name.strip().rstrip("., ")
    cleaned = COMPANY_SUFFIX_RE.sub("", cleaned).strip().rstrip("., ")
    return cleaned or name.strip()


def dedupe_postings(
    new_postings: list[dict[str, Any]],
    existing_postings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run 2-step deduplication by ID and (title, company, location, created)."""
    seen_ids = {str(p.get("id", "")) for p in existing_postings if p.get("id")}
    seen_tuples = {
        (
            str(p.get("title", "")).strip().lower(),
            str(p.get("company", "")).strip().lower(),
            str(p.get("location", "")).strip().lower(),
            str(p.get("created", ""))[:10],
        )
        for p in existing_postings
    }
    merged = list(existing_postings)
    for post in new_postings:
        pid = str(post.get("id", ""))
        sig = (
            str(post.get("title", "")).strip().lower(),
            str(post.get("company", "")).strip().lower(),
            str(post.get("location", "")).strip().lower(),
            str(post.get("created", ""))[:10],
        )
        if (pid and pid in seen_ids) or sig in seen_tuples:
            continue
        if pid:
            seen_ids.add(pid)
        seen_tuples.add(sig)
        merged.append(post)
    return merged, sorted(seen_ids)


def _contains_phrase(title_tokens: list[str], variant_tokens: list[str]) -> bool:
    """Return True if variant_tokens appears contiguously in title_tokens."""
    n = len(variant_tokens)
    return any(title_tokens[i : i + n] == variant_tokens for i in range(len(title_tokens) - n + 1))


def filter_relevant_postings(
    postings: list[dict[str, Any]],
    title_variants: list[str],
) -> list[dict[str, Any]]:
    """Keep postings whose title contains a variant's words contiguously in order."""
    variant_lists = [_ordered_tokens(v) for v in title_variants if _ordered_tokens(v)]
    if not variant_lists:
        return postings
    return [
        p
        for p in postings
        if any(_contains_phrase(_ordered_tokens(str(p.get("title", ""))), v) for v in variant_lists)
    ]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * pct
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def _annualize(val: float, country_code: CountryCode) -> float:
    """Normalize hourly, day-rate, and monthly pay to annual equivalents."""
    if country_code == "in":
        if 0 < val < 2000.0:
            return val * 2080.0
        if 2000.0 <= val < 150_000.0:
            return val * 12.0
        return val
    if 0 < val < 150.0:
        return val * 2080.0
    if 150.0 <= val < 1200.0:
        return val * 220.0
    return val


def _is_plausible_scaled(scaled: float, country_code: CountryCode) -> bool:
    """Reject implausible outlier salaries after scaling."""
    if country_code == "in":
        return 1.0 <= scaled <= 200.0
    return 15.0 <= scaled <= 600.0


def _extract_disclosed_salaries(
    postings: list[dict[str, Any]],
    divisor: float,
    country_code: CountryCode,
) -> tuple[list[float], int]:
    """Return scaled plausible disclosed salary midpoints and predicted count."""
    disclosed: list[float] = []
    predicted_count = 0
    for p in postings:
        if p.get("salary_is_predicted"):
            predicted_count += 1
            continue
        s_min = p.get("salary_min")
        s_max = p.get("salary_max")
        if s_min is not None and s_max is not None:
            mid = (
                _annualize(float(s_min), country_code)
                + _annualize(float(s_max), country_code)
            ) / 2.0
            scaled = mid / divisor
        elif s_min is not None:
            scaled = _annualize(float(s_min), country_code) / divisor
        elif s_max is not None:
            scaled = _annualize(float(s_max), country_code) / divisor
        else:
            continue
        if _is_plausible_scaled(scaled, country_code):
            disclosed.append(scaled)
    return sorted(disclosed), predicted_count


def classify_count_confidence(
    count: int,
    wide_spread: bool = False,
) -> str:
    """Classify insight confidence from posting count, downgrading wide IQR."""
    tier_order = ("High", "Medium", "Low")
    base = "Low"
    for min_count, label in COUNT_CONFIDENCE_RULES:
        if count >= min_count:
            base = label
            break
    if wide_spread and base != "Low":
        return tier_order[tier_order.index(base) + 1]
    return base


def _classify_outlook(
    n_postings: int,
    total_available: int,
    disclosure_pct: float,
    top_companies: list[tuple[str, int]],
) -> tuple[str, str]:
    """Determine hiring outlook and one-line reason from volume, pay, and concentration."""
    if n_postings < MIN_BRIEF_POSTINGS:
        return "Insufficient Data", "Too few matching postings to assess market competition."
    top_share = (top_companies[0][1] / n_postings) if top_companies else 0.0
    if total_available >= 500 and disclosure_pct < 20.0:
        return (
            "Hard to fill",
            "Demand-side proxy: high listing volume with low pay transparency.",
        )
    if total_available >= 100 or top_share >= 0.15:
        return (
            "Competitive",
            "Demand-side proxy: active hiring across employers; pay band matters.",
        )
    return (
        "Favourable",
        "Demand-side proxy: manageable employer competition relative to volume.",
    )


def format_salary(val: float | None, country_code: CountryCode) -> str:
    """Format scaled salary into human-readable annual string."""
    if val is None:
        return "Not disclosed"
    if country_code == "in":
        return f"₹{val:.1f}L per year"
    sym = COUNTRY_CONFIGS[country_code]["symbol"]
    return f"{sym}{round(val)}k per year"


def format_salary_range(
    low: float | None,
    high: float | None,
    country_code: CountryCode,
) -> str:
    """Format a salary IQR range consistently with format_salary."""
    if low is None or high is None:
        return "N/A"
    if country_code == "in":
        return f"₹{low:.1f}L – ₹{high:.1f}L per year"
    sym = COUNTRY_CONFIGS[country_code]["symbol"]
    return f"{sym}{round(low)}k – {sym}{round(high)}k per year"


def _evidence_items(postings: list[dict[str, Any]], limit: int = 5) -> list[dict[str, str]]:
    """Return traceable posting refs (id, title, company, redirect_url) from code."""
    return [
        {
            "id": str(p.get("id", "")),
            "title": str(p.get("title", "")),
            "company": str(p.get("company", "")),
            "redirect_url": str(p.get("redirect_url", "")),
        }
        for p in postings[:limit]
        if p.get("id")
    ]


def suggested_title_from_postings(postings: list[dict[str, Any]], fallback: str) -> str:
    """Pick the most common cleaned job title from analysed postings."""
    titles = Counter(
        str(p.get("title", "")).strip()
        for p in postings
        if str(p.get("title", "")).strip()
    )
    return titles.most_common(1)[0][0] if titles else fallback


def compute_market_stats(
    postings: list[dict[str, Any]],
    total_available: int,
    country_code: CountryCode,
    raw_fetched_count: int = 0,
    gate_passed_count: int = 0,
    api_failed: bool = False,
) -> dict[str, Any]:
    """Compute all deterministic market metrics from validated postings."""
    cfg = COUNTRY_CONFIGS[country_code]
    n_postings = len(postings)
    raw_count = raw_fetched_count or n_postings
    gate_count = gate_passed_count or n_postings
    title_gate_pct = round((gate_count / raw_count) * 100.0, 1) if raw_count else 100.0

    disclosed, predicted_count = _extract_disclosed_salaries(
        postings, cfg["divisor"], country_code
    )
    disclosed_count = len(disclosed)
    disclosure_pct = round((disclosed_count / n_postings) * 100.0, 1) if n_postings else 0.0

    median_sal = round(_percentile(disclosed, 0.50), 1) if disclosed else None
    iqr_low = round(_percentile(disclosed, 0.25), 1) if disclosed else None
    iqr_high = round(_percentile(disclosed, 0.75), 1) if disclosed else None
    iqr_range = format_salary_range(iqr_low, iqr_high, country_code)
    wide_iqr = (
        median_sal is not None
        and median_sal > 0
        and iqr_low is not None
        and iqr_high is not None
        and ((iqr_high - iqr_low) / median_sal) > IQR_SPREAD_RATIO_LIMIT
    )

    salary_posts = [
        p
        for p in postings
        if not p.get("salary_is_predicted")
        and (p.get("salary_min") is not None or p.get("salary_max") is not None)
    ]
    companies = Counter(
        _normalize_company(str(p.get("company", "Unknown")))
        for p in postings
        if str(p.get("company", "")).strip() not in ("", "Unknown")
    )
    top_companies = companies.most_common(5)
    outlook_label, outlook_reason = _classify_outlook(
        n_postings, total_available, disclosure_pct, top_companies
    )

    return {
        "n_postings": n_postings,
        "raw_fetched_count": raw_count,
        "gate_passed_count": gate_count,
        "title_gate_pct": title_gate_pct,
        "total_available": total_available,
        "country_code": country_code,
        "currency": cfg["currency"],
        "salary_unit": cfg["salary_unit"],
        "disclosed_count": disclosed_count,
        "predicted_count": predicted_count,
        "disclosure_pct": disclosure_pct,
        "median_salary": median_sal,
        "iqr_low": iqr_low,
        "iqr_high": iqr_high,
        "iqr_range": iqr_range,
        "confidence": classify_count_confidence(n_postings),
        "salary_confidence": classify_count_confidence(disclosed_count, wide_spread=wide_iqr),
        "outlook": outlook_label,
        "outlook_reason": outlook_reason,
        "api_failed": api_failed,
        "top_companies": top_companies,
        "evidence_posting_ids": [str(p["id"]) for p in postings[:5] if p.get("id")],
        "demand_evidence": _evidence_items(postings, 5),
        "salary_evidence": _evidence_items(salary_posts, 5),
    }


def _skill_patterns() -> list[tuple[re.Pattern[str], str]]:
    """Compile word-boundary patterns for SKILL_ALIASES."""
    patterns: list[tuple[re.Pattern[str], str]] = []
    for alias, canonical in SKILL_ALIASES.items():
        if alias in CASE_SENSITIVE_ALIASES:
            token = "TS" if alias == "ts" else canonical
            pat = re.compile(rf"(?<!\w){re.escape(token)}(?!\w)")
        else:
            pat = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE)
        patterns.append((pat, canonical))
    return patterns


def count_skills_deterministic(postings: list[dict[str, Any]]) -> dict[str, int]:
    """Count canonical concrete skills once per posting using SKILL_ALIASES."""
    counts, _ = _count_from_union(postings, [])
    return counts


def _count_from_union(
    postings: list[dict[str, Any]],
    llm_batches: list[dict[str, list[str]]],
) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Count each canonical skill once per posting and track matching posting IDs."""
    llm_by_id: dict[str, list[str]] = {}
    for batch in llm_batches:
        for pid, names in batch.items():
            llm_by_id.setdefault(str(pid), []).extend(names)

    patterns = _skill_patterns()
    counts: Counter[str] = Counter()
    evidence: dict[str, list[str]] = {}
    for post in postings:
        pid = str(post.get("id", ""))
        text = f"{post.get('title', '')} {post.get('description', '')}"
        matched = {canonical for pat, canonical in patterns if pat.search(text)}
        for raw_name in llm_by_id.get(pid, []):
            raw_clean = raw_name.strip()
            key = raw_clean.lower()
            if not key or key in GENERIC_SKILL_BLOCKLIST:
                continue
            canonical = SKILL_ALIASES.get(key, raw_clean)
            if canonical.lower() in GENERIC_SKILL_BLOCKLIST:
                continue
            if re.search(rf"(?<!\w){re.escape(raw_clean)}(?!\w)", text, re.IGNORECASE):
                matched.add(canonical)
        for canonical in matched:
            counts[canonical] += 1
            if pid and len(evidence.get(canonical, [])) < 5:
                evidence.setdefault(canonical, []).append(pid)
    return dict(counts), evidence


def merge_posting_skills(
    postings: list[dict[str, Any]],
    llm_batches: list[dict[str, list[str]]],
) -> tuple[list[tuple[str, int]], dict[str, list[str]]]:
    """Merge deterministic + per-posting LLM skills without double counting."""
    counts, evidence = _count_from_union(postings, llm_batches)
    n_posts = len(postings)
    top = Counter(counts).most_common(15)
    assert all(cnt <= n_posts for _, cnt in top), "Skill count exceeded n_postings"
    top_evidence = {name: evidence.get(name, []) for name, _ in top}
    return top, top_evidence
