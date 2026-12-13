import json
import os
import time
from typing import Any

import httpx
from langchain_core.tools import tool

ADZUNA_BASE_URL = os.getenv("ADZUNA_BASE_URL", "")

COUNTRY_CURRENCY: dict[str, str] = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
    "br": "BRL",
    "pl": "PLN",
    "mx": "MXN",
    "at": "EUR",
    "be": "EUR",
    "ch": "CHF",
    "es": "EUR",
    "it": "EUR",
}


def normalize_country_code(code: str) -> str:
    """Ensure country code is a valid 2-letter Adzuna code; default to 'us'."""
    c = (code or "").strip().lower()
    return c if c in COUNTRY_CURRENCY else "us"


@tool
def fetch_adzuna_jobs(
    query: str,
    location: str,
    country_code: str = "us",
    days_old: int = 30,
    max_results: int = 50,
) -> str:
    """
    Search real job postings using the Adzuna Jobs API.

    Args:
        query: Job title or keyword phrase (e.g. 'Data Analyst').
        location: City, state, or region (e.g. 'Bangalore', 'Austin, Texas').
        country_code: 2-letter Adzuna country code (e.g. 'in', 'us', 'gb').
        days_old: Maximum posting age in days (1 to 90).
        max_results: Maximum postings to fetch (capped at 100 per tool call).

    Returns:
        JSON string with keys: postings (list), total_available (int), error (str|None).
    """
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()

    if not app_id or not app_key or "your_adzuna" in app_id.lower():
        return json.dumps({
            "postings": [],
            "total_available": 0,
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in .env.",
        })

    cc = normalize_country_code(country_code)
    results_per_page = 50
    max_results = max(1, min(int(max_results), 100))
    max_pages = (max_results + results_per_page - 1) // results_per_page

    collected: list[dict[str, Any]] = []
    total_available = 0
    error_msg: str | None = None

    with httpx.Client(timeout=15.0) as client:
        for page in range(1, max_pages + 1):
            url = f"{ADZUNA_BASE_URL}/{cc}/search/{page}"
            params = {
                "app_id": app_id,
                "app_key": app_key,
                "results_per_page": min(results_per_page, max_results - len(collected)),
                "what": query,
                "content-type": "application/json",
            }
            if location and location.strip():
                params["where"] = location.strip()
            if days_old:
                params["max_days_old"] = max(1, min(int(days_old), 90))

            # Simple retry for transient rate limits / timeouts
            response = None
            for attempt in range(2):
                try:
                    response = client.get(url, params=params)
                    if response.status_code == 429 and attempt == 0:
                        time.sleep(1.5)
                        continue
                    break
                except httpx.TimeoutException:
                    if attempt == 0:
                        time.sleep(1.0)
                        continue
                    error_msg = f"Adzuna API timed out for '{query}' in '{location}'."
                    break
                except httpx.RequestError as exc:
                    error_msg = f"Adzuna network error: {exc}"
                    break

            if response is None:
                break

            if response.status_code in (401, 403):
                error_msg = "Adzuna API authentication failed. Check ADZUNA_APP_ID and ADZUNA_APP_KEY."
                break
            if response.status_code == 429:
                error_msg = "Adzuna API rate limit reached (HTTP 429). Continuing with collected postings."
                break
            if response.status_code >= 400:
                error_msg = f"Adzuna API returned HTTP {response.status_code} for '{query}' in '{location}'."
                break

            try:
                payload = response.json()
            except ValueError:
                error_msg = "Adzuna API returned invalid JSON."
                break

            total_available = max(total_available, int(payload.get("count", 0) or 0))
            items = payload.get("results", []) or []
            if not items:
                break

            for item in items:
                collected.append({
                    "id": str(item.get("id", "")),
                    "title": (item.get("title") or "").strip(),
                    "company": ((item.get("company") or {}).get("display_name") or "Unknown").strip(),
                    "location": ((item.get("location") or {}).get("display_name") or "").strip(),
                    "description": (item.get("description") or "").strip()[:1200],
                    "created": item.get("created") or "",
                    "salary_min": item.get("salary_min"),
                    "salary_max": item.get("salary_max"),
                    "salary_is_predicted": bool(item.get("salary_is_predicted", False)),
                    "contract_time": item.get("contract_time") or "",
                    "contract_type": item.get("contract_type") or "",
                    "redirect_url": item.get("redirect_url") or "",
                    "country_code": cc,
                    "source_query": query,
                })

            if len(items) < results_per_page or len(collected) >= max_results:
                break

    return json.dumps({
        "postings": collected,
        "total_available": total_available,
        "error": error_msg,
    })


def dedupe_postings(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate postings by Adzuna ID or normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique: list[dict[str, Any]] = []

    for p in postings:
        pid = str(p.get("id") or "").strip()
        key = (
            (p.get("title") or "").strip().lower(),
            (p.get("company") or "").strip().lower(),
            (p.get("location") or "").strip().lower(),
        )
        if pid and pid in seen_ids:
            continue
        if key != ("", "", "") and key in seen_keys:
            continue
        if pid:
            seen_ids.add(pid)
        seen_keys.add(key)
        unique.append(p)

    return unique
