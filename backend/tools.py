import json
import os
import statistics
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from langchain_core.tools import tool

ADZUNA_BASE_URL = os.getenv("ADZUNA_BASE_URL", "https://api.adzuna.com/v1/api/jobs")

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


# Validates a 2-letter Adzuna country code and falls back to 'us' if unsupported.
def normalize_country_code(code: str) -> str:
    """Ensure country code is a valid 2-letter Adzuna code; default to 'us'."""
    c = (code or "").strip().lower()
    return c if c in COUNTRY_CURRENCY else "us"


# LangChain tool that queries the Adzuna Jobs API with retry and error handling.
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

            # Simple retry 
            response = None
            for attempt in range(2):
                try:
                    response = client.get(url, params=params)
                    if response.status_code == 429 and attempt == 0:
                        time.sleep(2) # wait before making another request 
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


# Removes duplicate job postings by ID or normalized (title, company, location).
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


# Calculates a linear-interpolated percentile value from a sorted list of numbers.
def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolated percentile for small or large lists."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * pct
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    d = k - f
    return sorted_vals[f] + d * (sorted_vals[c] - sorted_vals[f])


# Computes annual salary range, median, quartiles, and disclosure rate in one currency.
def compute_compensation_stats(
    postings: list[dict[str, Any]],
    country_code: str = "us",
    requested_currency: str | None = None,
) -> dict[str, Any]:
    """Compute annual salary stats (median, middle 50%, disclosed share) in one currency."""
    cc = normalize_country_code(country_code)
    currency = COUNTRY_CURRENCY.get(cc, "USD")
    req_curr = (requested_currency or "").strip().upper() or None
    total = len(postings)
    annual_midpoints: list[float] = []
    hourly_converted = 0
    predicted_count = 0
    notes: list[str] = []

    if req_curr and req_curr != currency:
        notes.append(
            f"Requested currency was {req_curr}, but source postings are reported in {currency}; "
            f"figures are kept in {currency} without live FX conversion."
        )

    for p in postings:
        s_min = p.get("salary_min")
        s_max = p.get("salary_max")
        if p.get("salary_is_predicted"):
            predicted_count += 1
        if s_min is None and s_max is None:
            continue
        try:
            low = float(s_min) if s_min is not None else float(s_max)
            high = float(s_max) if s_max is not None else float(s_min)
        except (TypeError, ValueError):
            continue
        mid = (low + high) / 2.0
        if mid <= 0:
            continue

        # Likely hourly rate heuristic for currencies where annual pay >> 250
        if cc in {"us", "gb", "ca", "au", "de", "fr", "nl", "sg", "nz", "ch"} and mid < 250:
            mid *= 2080
            hourly_converted += 1

        annual_midpoints.append(mid)

    disclosed_count = len(annual_midpoints)
    disclosed_pct = round((disclosed_count / total) * 100, 1) if total > 0 else 0.0

    if hourly_converted:
        notes.append(f"Converted {hourly_converted} likely hourly salary posting(s) to annual (x2,080 hours).")
    if predicted_count:
        notes.append(f"{predicted_count} posting(s) include Adzuna-predicted salaries.")

    if not annual_midpoints:
        notes.append("No usable salary figures were disclosed in the gathered postings.")
        return {
            "currency": currency,
            "requested_currency": req_curr,
            "period": "annual",
            "total_postings": total,
            "disclosed_count": 0,
            "disclosed_pct": 0.0,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
            "notes": notes,
        }

    annual_midpoints.sort()
    return {
        "currency": currency,
        "requested_currency": req_curr,
        "period": "annual",
        "total_postings": total,
        "disclosed_count": disclosed_count,
        "disclosed_pct": disclosed_pct,
        "min": round(annual_midpoints[0]),
        "p25": round(_percentile(annual_midpoints, 0.25)),
        "median": round(statistics.median(annual_midpoints)),
        "p75": round(_percentile(annual_midpoints, 0.75)),
        "max": round(annual_midpoints[-1]),
        "notes": notes,
    }


# Groups job postings into age buckets (last 7 days, 8-30 days, older, unknown).
def compute_recency_stats(postings: list[dict[str, Any]]) -> dict[str, int]:
    """Bucket postings by age so demand insights are grounded in exact dates."""
    now = datetime.now(timezone.utc)
    buckets = {"last_7_days": 0, "days_8_to_30": 0, "older_than_30_days": 0, "unknown_date": 0}
    for p in postings:
        raw = p.get("created") or ""
        if not raw:
            buckets["unknown_date"] += 1
            continue
        try:
            age_days = (now - datetime.fromisoformat(raw.replace("Z", "+00:00"))).days
            if age_days <= 7:
                buckets["last_7_days"] += 1
            elif age_days <= 30:
                buckets["days_8_to_30"] += 1
            else:
                buckets["older_than_30_days"] += 1
        except ValueError:
            buckets["unknown_date"] += 1
    return buckets


# Formats the structured MarketBrief dictionary into readable client-ready Markdown.
def render_brief_markdown(brief: dict[str, Any]) -> str:
    """Render a structured MarketBrief dictionary into clean, CSM-ready Markdown."""
    role = brief.get("role", "Role")
    location = brief.get("location", "Location")
    outlook = brief.get("hiring_outlook", "Unknown")
    outlook_reason = brief.get("outlook_reason", "")
    summary = brief.get("summary", "")
    insights = brief.get("insights", [])
    recs = brief.get("recommendations", {})
    notes = brief.get("run_notes", {})

    lines = [
        f"# Talent Market Brief: {role} — {location}",
        "",
        f"**Hiring Outlook:** **{outlook}** — {outlook_reason}",
        "",
        "## Summary",
        summary,
        "",
        "## Key Insights",
    ]

    for ins in insights:
        dim = ins.get("dimension", "General")
        conf = ins.get("confidence", "Low")
        count = ins.get("posting_count", 0)
        finding = ins.get("finding", "")
        lines.append(f"- **[{dim}]** ({conf} confidence, n={count}): {finding}")

    lines.extend([
        "",
        "## Recommendations",
        f"- **Suggested Job Title:** {recs.get('suggested_job_title', 'N/A')}",
        f"- **Salary Band:** {recs.get('salary_band', 'N/A')}",
        f"- **Top Skills to Lead JD:** {', '.join(recs.get('top_skills_for_jd', [])) or 'N/A'}",
        "",
        "## Run Notes",
        f"- **Postings Analysed:** {notes.get('postings_analysed', 0)}",
        f"- **Search Retries Used:** {notes.get('retries_used', 0)} / 2",
    ])

    questions = notes.get("questions_asked") or []
    answers = notes.get("answers_given") or ""
    if questions:
        lines.append("- **Clarifying Questions Asked:**")
        for q in questions:
            lines.append(f"  - {q}")
        lines.append(f"- **User Answers:** {answers or '(none provided)'}")
    else:
        lines.append("- **Clarifying Questions Asked:** None (request was clear)")

    assumptions = notes.get("assumptions") or []
    if assumptions:
        lines.append("- **Assumptions & Caveats:**")
        for a in assumptions:
            lines.append(f"  - {a}")

    return "\n".join(lines).strip() + "\n"
