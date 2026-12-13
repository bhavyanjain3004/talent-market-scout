"""Adzuna Jobs API tool with local JSON caching and exponential backoff."""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import (
    CACHE_DIR,
    CACHE_TTL_SECONDS,
    COUNTRY_ALIASES,
    COUNTRY_CONFIGS,
    DEFAULT_MAX_DAYS_OLD,
    DEFAULT_TARGET_COUNT,
    RESULTS_PER_PAGE,
)


class RetryableAdzunaError(Exception):
    """Raised on HTTP 429 or 5xx responses to trigger tenacity backoff."""


def _cache_path(
    country_code: str,
    query: str,
    location: str,
    max_days_old: int,
    page: int,
    param_style: str,
) -> Path:
    """Build deterministic cache file path including Adzuna param style."""
    key_raw = (
        f"{country_code}|{param_style}|{query.strip().lower()}|"
        f"{location.strip().lower()}|{max_days_old}|{page}"
    )
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{country_code}_{digest}.json"


def _read_cache(path: Path) -> dict[str, Any] | None:
    """Return cached JSON payload if present and within TTL."""
    if not path.exists():
        return None
    if (time.time() - path.stat().st_mtime) > CACHE_TTL_SECONDS:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_cache(path: Path, payload: dict[str, Any]) -> None:
    """Persist raw API JSON payload to local cache directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@retry(
    retry=retry_if_exception_type((RetryableAdzunaError, httpx.TransportError)),
    wait=wait_exponential(multiplier=1, min=2, max=16),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _fetch_adzuna_page(
    country_code: str,
    page: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Execute one Adzuna search request with retry on 429/5xx."""
    url = f"https://api.adzuna.com/v1/api/jobs/{country_code}/search/{page}"
    with httpx.Client(timeout=15.0) as client:
        response = client.get(url, params=params)
    if response.status_code == 429 or response.status_code >= 500:
        raise RetryableAdzunaError(f"Adzuna HTTP {response.status_code}")
    response.raise_for_status()
    return response.json()


def _display_name(val: Any, default: str = "") -> str:
    """Extract display_name from a nested Adzuna dict or plain string."""
    if isinstance(val, dict):
        return str(val.get("display_name", default)).strip()
    return str(val).strip() if val else default


def _normalize_posting(raw: dict[str, Any]) -> dict[str, Any]:
    """Map a raw Adzuna result object into our canonical Posting dictionary."""
    category = raw.get("category")
    predicted_raw = raw.get("salary_is_predicted", "0")
    return {
        "id": str(raw.get("id", "")),
        "title": str(raw.get("title", "")).strip(),
        "company": _display_name(raw.get("company"), "Unknown"),
        "location": _display_name(raw.get("location")),
        "description": str(raw.get("description", "")).strip(),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(predicted_raw) == "1" or predicted_raw is True,
        "created": str(raw.get("created", "")),
        "redirect_url": str(raw.get("redirect_url", "")),
        "category": str(category.get("label", "")) if isinstance(category, dict) else str(category or ""),
    }


def _fetch_or_load(
    country_code: str,
    query: str,
    location: str,
    max_days_old: int,
    page: int,
    app_id: str,
    app_key: str,
) -> dict[str, Any]:
    """Load page from cache or fetch from Adzuna and cache it."""
    param_style = "what_or" if " OR " in query else "title_only"
    path = _cache_path(country_code, query, location, max_days_old, page, param_style)
    cached = _read_cache(path)
    if cached is not None:
        return cached
    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": RESULTS_PER_PAGE,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    if param_style == "what_or":
        params["what_or"] = query.replace(" OR ", " ")
    else:
        params["title_only"] = query

    loc_clean = location.strip()
    country_names = {cfg["default_location"].lower() for cfg in COUNTRY_CONFIGS.values()}
    suffixes = sorted(country_names | set(COUNTRY_ALIASES.keys()), key=len, reverse=True)
    for cname in suffixes:
        suffix = f", {cname}"
        if loc_clean.lower().endswith(suffix):
            loc_clean = loc_clean[: -len(suffix)].strip()
            break
    loc_low = loc_clean.lower()
    if loc_low and loc_low not in country_names and loc_low not in COUNTRY_ALIASES:
        params["where"] = loc_clean
    data = _fetch_adzuna_page(country_code, page, params)
    _write_cache(path, data)
    return data


@tool(response_format="content_and_artifact")
def search_adzuna(
    query: str,
    location: str,
    country_code: str = "in",
    max_days_old: int = DEFAULT_MAX_DAYS_OLD,
    target_count: int = DEFAULT_TARGET_COUNT,
) -> tuple[str, dict[str, Any]]:
    """Search Adzuna job postings for a role query and location in a country."""
    app_id = os.getenv("ADZUNA_APP_ID", "")
    app_key = os.getenv("ADZUNA_APP_KEY", "")
    if not app_id or not app_key:
        err = "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment."
        return err, {"postings": [], "total_available": 0, "errors": [err], "api_failed": True}

    pages = max(1, (target_count + RESULTS_PER_PAGE - 1) // RESULTS_PER_PAGE)
    postings: list[dict[str, Any]] = []
    errors: list[str] = []
    total_available = 0

    for page in range(1, pages + 1):
        try:
            data = _fetch_or_load(
                country_code, query, location, max_days_old, page, app_id, app_key
            )
        except httpx.HTTPStatusError as exc:
            errors.append(f"Page {page} failed: HTTP {exc.response.status_code}")
            break
        except httpx.TransportError as exc:
            errors.append(f"Page {page} failed: {type(exc).__name__}")
            break
        except Exception as exc:
            errors.append(f"Page {page} failed: {type(exc).__name__}")
            break
        total_available = max(total_available, int(data.get("count") or 0))
        results = data.get("results", [])
        postings.extend(_normalize_posting(item) for item in results)
        if len(results) < RESULTS_PER_PAGE or len(postings) >= target_count:
            break

    summary = (
        f"Fetched {len(postings)} postings for '{query}' in '{location}' "
        f"({country_code}); total_available={total_available}."
    )
    artifact = {
        "postings": postings[:target_count],
        "total_available": total_available,
        "errors": errors,
        "api_failed": len(postings) == 0 and len(errors) > 0,
    }
    return summary, artifact
