import json
import os
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from state import BatchAnalysis, ClarityCheck, GraphState, MarketBrief, SearchPlan
from tools import (
    compute_compensation_stats,
    compute_recency_stats,
    dedupe_postings,
    fetch_adzuna_jobs,
    render_brief_markdown,
)

# Load backend/.env first, then fall back to repo root .env if present
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv()

BATCH_SIZE = 200


def get_llm() -> ChatGoogleGenerativeAI:
    """Create the configured Gemini chat model."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or "your_gemini" in api_key.lower():
        raise ValueError("Missing GEMINI_API_KEY in backend/.env or .env.")

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=0,
    )


# ---------------------------------------------------------------------------
# Phase 2 Nodes: Intake -> Clarity Check -> Optional HITL Pause
# ---------------------------------------------------------------------------

def intake_node(state: GraphState) -> dict[str, Any]:
    """Normalize incoming hiring request fields and initialize defaults."""
    return {
        "role": (state.get("role") or "").strip(),
        "location": (state.get("location") or "").strip(),
        "seniority": (state.get("seniority") or "").strip() or None,
        "work_mode": (state.get("work_mode") or "").strip() or None,
        "currency": (state.get("currency") or "").strip() or None,
        "asked_once": bool(state.get("asked_once", False)),
        "clarifying_questions": state.get("clarifying_questions") or [],
        "user_answers": state.get("user_answers") or "",
        "retry_count": int(state.get("retry_count", 0)),
        "target_min_postings": int(os.getenv("MIN_POSTINGS_TARGET", "15")),
        "postings": state.get("postings") or [],
        "assumptions": state.get("assumptions") or [],
        "errors": state.get("errors") or [],
    }


def check_clarity_node(state: GraphState) -> dict[str, Any]:
    """Ask Gemini whether the role and location are specific enough to search."""
    role = state.get("role", "")
    location = state.get("location", "")
    seniority = state.get("seniority") or "not specified"
    work_mode = state.get("work_mode") or "not specified"
    currency = state.get("currency") or "not specified"

    prompt = f"""You are a talent market scout preparing to search live job postings.
Decide whether this hiring request is clear enough to search without asking the user first.

Request:
- Role: {role}
- Location: {location}
- Seniority: {seniority}
- Work mode: {work_mode}
- Currency: {currency}

Rules:
- Mark is_clear=False if the role is overly broad (e.g. just "Engineer", "Analyst", "Manager", "Developer")
  OR the location is vague/broad (e.g. a large state/country like "Texas", "USA", "India" without a city or explicit state-wide intent).
- Mark is_clear=True if the role and location are reasonably specific (e.g. "Data Analyst" in "Bangalore", "Senior React Developer" in "London").
- If is_clear=False, write 1 to 3 short, targeted clarifying questions.
- If is_clear=True, leave clarifying_questions empty."""

    llm = get_llm().with_structured_output(ClarityCheck)
    result: ClarityCheck = llm.invoke(prompt)

    return {
        "is_clear": result.is_clear,
        "clarity_reasoning": result.reasoning,
        "clarifying_questions": result.clarifying_questions[:3],
    }


def route_after_clarity(state: GraphState) -> Literal["clarify", "plan_search"]:
    """Conditional edge: pause for user input if ambiguous, otherwise plan the search."""
    if not state.get("is_clear", True) and not state.get("asked_once", False):
        return "clarify"
    return "plan_search"


def clarify_node(state: GraphState) -> dict[str, Any]:
    """
    Human-in-the-loop pause using LangGraph interrupt().
    The caller resumes on the same thread_id with Command(resume=<user_answer_text>).
    """
    questions = state.get("clarifying_questions") or [
        "Could you specify the exact role specialization and target city?"
    ]
    user_response = interrupt({
        "type": "clarification",
        "questions": questions,
        "reasoning": state.get("clarity_reasoning", ""),
    })

    answers = str(user_response).strip() if user_response is not None else ""
    assumptions = list(state.get("assumptions") or [])
    if not answers:
        assumptions.append(
            "User gave a blank/vague clarifying answer; proceeding with broadest reasonable interpretation."
        )

    return {
        "user_answers": answers,
        "asked_once": True,
        "is_clear": True,
        "assumptions": assumptions,
    }

def plan_search_node(state: GraphState) -> dict[str, Any]:
    """Draft a structured SearchPlan incorporating any clarifying answers."""
    prompt = f"""You are a talent market scout. Create a search plan for the Adzuna Jobs API.

Hiring request:
- Role: {state.get('role', '')}
- Location: {state.get('location', '')}
- Seniority: {state.get('seniority') or 'not specified'}
- Work mode: {state.get('work_mode') or 'not specified'}
- Clarifying answers from user: {state.get('user_answers') or 'none'}

Instructions:
- Provide 2 to 3 clean, commonly posted job title variants.
- Pick the best matching 2-letter Adzuna country code (e.g. 'in' for India/Bangalore, 'us' for USA/Texas/Austin, 'gb' for UK/London, 'ca', 'au', 'de', 'fr', 'nl', 'sg').
- Set location to the cleanest city/state string (e.g. 'Bangalore', 'Austin', 'London').
- Set days_old to 30 and target_postings to 50."""

    llm = get_llm().with_structured_output(SearchPlan)
    plan: SearchPlan = llm.invoke(prompt)

    return {"search_plan": plan.model_dump()}


def fetch_postings_node(state: GraphState) -> dict[str, Any]:
    """Bind fetch_adzuna_jobs tool to Gemini, execute tool calls, and deduplicate."""
    plan = state.get("search_plan") or {}
    variants = plan.get("title_variants") or [state.get("role", "")]
    location = plan.get("location") or state.get("location", "")
    country_code = plan.get("country_code") or "us"
    days_old = int(plan.get("days_old") or 30)
    target = int(plan.get("target_postings") or 50)
    per_query = max(20, min(50, target // max(1, len(variants)) + 15))

    prompt = f"""Fetch job postings using the fetch_adzuna_jobs tool.
Call fetch_adzuna_jobs ONCE for each title variant below:
- Title variants: {variants}
- Location: {location}
- Country code: {country_code}
- Max days old: {days_old}
- Max results per call: {per_query}

Do not answer in text — issue the tool calls."""

    llm_with_tools = get_llm().bind_tools([fetch_adzuna_jobs])
    response = llm_with_tools.invoke(prompt)

    existing = list(state.get("postings") or [])
    new_postings: list[dict[str, Any]] = []
    errors = list(state.get("errors") or [])

    tool_calls = getattr(response, "tool_calls", None) or []
    for call in tool_calls:
        if call.get("name") == "fetch_adzuna_jobs":
            raw = fetch_adzuna_jobs.invoke(call.get("args") or {})
            try:
                data = json.loads(raw)
                new_postings.extend(data.get("postings") or [])
                if data.get("error"):
                    errors.append(data["error"])
            except ValueError:
                errors.append("Failed to parse Adzuna tool output.")

    # Fallback if the model ever skipped emitting tool calls
    if not tool_calls and variants:
        raw = fetch_adzuna_jobs.invoke({
            "query": variants[0],
            "location": location,
            "country_code": country_code,
            "days_old": days_old,
            "max_results": 50,
        })
        try:
            data = json.loads(raw)
            new_postings.extend(data.get("postings") or [])
            if data.get("error"):
                errors.append(data["error"])
        except ValueError:
            errors.append("Failed to parse fallback Adzuna tool output.")

    deduped = dedupe_postings(existing + new_postings)
    return {
        "postings": deduped,
        "errors": errors,
    }


def route_after_fetch(state: GraphState) -> Literal["broaden_search", "analyse"]:
    """Conditional edge: retry up to 2 times if too few postings were found."""
    postings_count = len(state.get("postings") or [])
    min_target = int(state.get("target_min_postings") or 15)
    retries = int(state.get("retry_count") or 0)

    if postings_count < min_target and retries < 2:
        return "broaden_search"
    return "analyse"


def broaden_search_node(state: GraphState) -> dict[str, Any]:
    """Widen the search plan after a low-volume fetch (max 2 retries)."""
    current_plan = state.get("search_plan") or {}
    retry_num = int(state.get("retry_count") or 0) + 1
    found = len(state.get("postings") or [])

    prompt = f"""Previous search returned only {found} unique postings (below target).
Broaden the search plan for retry #{retry_num} of 2.

Current plan: {json.dumps(current_plan)}
Original request: {state.get('role')} in {state.get('location')} (answers: {state.get('user_answers') or 'none'})

How to broaden:
- On retry 1: add broader/adjacent title variants and increase days_old to 60.
- On retry 2: broaden the location (e.g. metro/state or empty string '' for nationwide) and set days_old to 90.
Keep country_code accurate."""

    llm = get_llm().with_structured_output(SearchPlan)
    broader_plan: SearchPlan = llm.invoke(prompt)

    assumptions = list(state.get("assumptions") or [])
    assumptions.append(
        f"Retry {retry_num}/2: broadened search from {found} postings — {broader_plan.rationale or 'wider titles/window/location'}."
    )

    return {
        "search_plan": broader_plan.model_dump(),
        "retry_count": retry_num,
        "assumptions": assumptions,
    }


# ---------------------------------------------------------------------------
# Phase 4 & 5 Nodes: Batched Analysis -> Structured Market Brief
# ---------------------------------------------------------------------------

def analyse_node(state: GraphState) -> dict[str, Any]:
    """
    Compute deterministic pay/recency stats and analyse postings with Gemini
    in batches of up to 200 so prompts stay inside the context window.
    """
    postings = state.get("postings") or []
    plan = state.get("search_plan") or {}
    country_code = plan.get("country_code") or "us"

    comp_stats = compute_compensation_stats(postings, country_code=country_code)
    recency = compute_recency_stats(postings)

    assumptions = list(state.get("assumptions") or [])
    assumptions.extend(comp_stats.get("notes") or [])

    if not postings:
        assumptions.append("No relevant postings were returned; brief is directional only.")
        return {
            "comp_stats": {**comp_stats, "recency": recency},
            "batch_analyses": [],
            "merged_skills": [],
            "merged_employers": [],
            "assumptions": assumptions,
        }

    if len(postings) < int(state.get("target_min_postings") or 15):
        assumptions.append(
            f"Only {len(postings)} unique posting(s) found after {state.get('retry_count', 0)}/2 retries; insights carry lower confidence."
        )

    skill_totals: dict[str, int] = {}
    employer_totals: dict[str, int] = {}
    batch_results: list[dict[str, Any]] = []
    llm = get_llm().with_structured_output(BatchAnalysis)

    for start in range(0, len(postings), BATCH_SIZE):
        batch = postings[start : start + BATCH_SIZE]
        compact = [
            {
                "title": p.get("title", ""),
                "company": p.get("company", ""),
                "location": p.get("location", ""),
                "description": (p.get("description") or "")[:450],
            }
            for p in batch
        ]
        prompt = f"""Analyse this batch of {len(batch)} real job postings for {state.get('role')} in {state.get('location')}.

Rules:
- Count each skill AT MOST ONCE per posting.
- Merge obvious spelling variants into one canonical name (e.g. "Postgres" + "PostgreSQL" -> "PostgreSQL", "JS" + "JavaScript" -> "JavaScript", "PowerBI" + "Power BI" -> "Power BI").
- Return the top 15 skills and top 10 hiring employers in this batch.
- Keep counts strictly <= {len(batch)}.

Postings JSON:
{json.dumps(compact, ensure_ascii=False)}"""

        result: BatchAnalysis = llm.invoke(prompt)
        batch_results.append(result.model_dump())

        for sc in result.skills:
            key = sc.skill.strip()
            skill_totals[key] = skill_totals.get(key, 0) + int(sc.count)
        for ec in result.top_employers:
            key = ec.employer.strip()
            employer_totals[key] = employer_totals.get(key, 0) + int(ec.count)

    merged_skills = [
        {"skill": k, "count": min(v, len(postings))}
        for k, v in sorted(skill_totals.items(), key=lambda x: x[1], reverse=True)[:15]
    ]
    merged_employers = [
        {"employer": k, "count": min(v, len(postings))}
        for k, v in sorted(employer_totals.items(), key=lambda x: x[1], reverse=True)[:10]
    ]

    return {
        "comp_stats": {**comp_stats, "recency": recency},
        "batch_analyses": batch_results,
        "merged_skills": merged_skills,
        "merged_employers": merged_employers,
        "assumptions": assumptions,
    }


def write_brief_node(state: GraphState) -> dict[str, Any]:
    """Generate the final structured MarketBrief (JSON + rendered Markdown)."""
    postings = state.get("postings") or []
    comp_stats = state.get("comp_stats") or {}
    merged_skills = state.get("merged_skills") or []
    merged_employers = state.get("merged_employers") or []
    assumptions = list(state.get("assumptions") or [])
    errors = state.get("errors") or []

    if errors:
        assumptions.extend([f"Tool warning: {e}" for e in errors[:3]])

    prompt = f"""You are a senior talent market analyst writing a client-ready brief for a Joveo CSM.
Use ONLY the evidence below — do not invent numbers or salaries.

Role: {state.get('role')}
Location: {state.get('location')}
Seniority: {state.get('seniority') or 'not specified'}
Work mode: {state.get('work_mode') or 'not specified'}

Evidence:
- Total unique postings analysed: {len(postings)}
- Retries used: {state.get('retry_count', 0)} / 2
- Recency buckets: {json.dumps(comp_stats.get('recency', {}))}
- Compensation stats (annual, {comp_stats.get('currency', 'USD')}): {json.dumps({k: v for k, v in comp_stats.items() if k != 'recency'})}
- Top hiring employers: {json.dumps(merged_employers)}
- Top skills (count = postings mentioning skill): {json.dumps(merged_skills)}
- Clarifying questions asked: {json.dumps(state.get('clarifying_questions') or [])}
- User answers: {state.get('user_answers') or 'none'}
- Assumptions/warnings: {json.dumps(assumptions)}

Confidence tag thresholds (MUST follow strictly):
- High: >= 20 relevant postings (and >= 5 with disclosed pay for Compensation insights)
- Medium: 8-19 relevant postings (or 3-4 with disclosed pay for Compensation insights)
- Low: < 8 relevant postings (or < 3 with disclosed pay for Compensation insights)

Requirements:
- Summary: 2-3 crisp sentences tailored to this role and location.
- Insights: 3-6 specific findings covering Demand & Volume, Compensation, and Skills, each with exact posting_count and confidence tag.
- Recommendations: suggested job title, realistic salary band in one currency/period (or caveat if pay data is sparse), and 5-8 top skills to lead the JD.
- Hiring outlook: exactly one of 'Favourable', 'Competitive', or 'Hard to fill' with a one-line reason.
- Run notes: include questions asked, answers given, postings analysed={len(postings)}, retries used={state.get('retry_count', 0)}, and key assumptions."""

    llm = get_llm().with_structured_output(MarketBrief)
    brief: MarketBrief = llm.invoke(prompt)

    # Ensure deterministic run_notes fields always match actual graph state
    brief.run_notes.postings_analysed = len(postings)
    brief.run_notes.retries_used = int(state.get("retry_count") or 0)
    brief.run_notes.questions_asked = list(state.get("clarifying_questions") or [])
    brief.run_notes.answers_given = state.get("user_answers") or ""

    brief_dict = brief.model_dump()
    markdown = render_brief_markdown(brief_dict)

    return {
        "market_brief": brief_dict,
        "brief_markdown": markdown,
    }



def plan_search_node(state: GraphState) -> dict[str, Any]:
    """Draft a structured SearchPlan incorporating any clarifying answers."""
    prompt = f"""You are a talent market scout. Create a search plan for the Adzuna Jobs API.

Hiring request:
- Role: {state.get('role', '')}
- Location: {state.get('location', '')}
- Seniority: {state.get('seniority') or 'not specified'}
- Work mode: {state.get('work_mode') or 'not specified'}
- Clarifying answers from user: {state.get('user_answers') or 'none'}

Instructions:
- Provide 2 to 3 clean, commonly posted job title variants.
- Pick the best matching 2-letter Adzuna country code (e.g. 'in' for India/Bangalore, 'us' for USA/Texas/Austin, 'gb' for UK/London, 'ca', 'au', 'de', 'fr', 'nl', 'sg').
- Set location to the cleanest city/state string (e.g. 'Bangalore', 'Austin', 'London').
- Set days_old to 30 and target_postings to 50."""

    llm = get_llm().with_structured_output(SearchPlan)
    plan: SearchPlan = llm.invoke(prompt)

    return {"search_plan": plan.model_dump()}


def fetch_postings_node(state: GraphState) -> dict[str, Any]:
    """Bind fetch_adzuna_jobs tool to Gemini, execute tool calls, and deduplicate."""
    plan = state.get("search_plan") or {}
    variants = plan.get("title_variants") or [state.get("role", "")]
    location = plan.get("location") or state.get("location", "")
    country_code = plan.get("country_code") or "us"
    days_old = int(plan.get("days_old") or 30)
    target = int(plan.get("target_postings") or 50)
    per_query = max(20, min(50, target // max(1, len(variants)) + 15))

    prompt = f"""Fetch job postings using the fetch_adzuna_jobs tool.
Call fetch_adzuna_jobs ONCE for each title variant below:
- Title variants: {variants}
- Location: {location}
- Country code: {country_code}
- Max days old: {days_old}
- Max results per call: {per_query}

Do not answer in text — issue the tool calls."""

    llm_with_tools = get_llm().bind_tools([fetch_adzuna_jobs])
    response = llm_with_tools.invoke(prompt)

    existing = list(state.get("postings") or [])
    new_postings: list[dict[str, Any]] = []
    errors = list(state.get("errors") or [])

    tool_calls = getattr(response, "tool_calls", None) or []
    for call in tool_calls:
        if call.get("name") == "fetch_adzuna_jobs":
            raw = fetch_adzuna_jobs.invoke(call.get("args") or {})
            try:
                data = json.loads(raw)
                new_postings.extend(data.get("postings") or [])
                if data.get("error"):
                    errors.append(data["error"])
            except ValueError:
                errors.append("Failed to parse Adzuna tool output.")

    # Fallback if the model ever skipped emitting tool calls
    if not tool_calls and variants:
        raw = fetch_adzuna_jobs.invoke({
            "query": variants[0],
            "location": location,
            "country_code": country_code,
            "days_old": days_old,
            "max_results": 50,
        })
        try:
            data = json.loads(raw)
            new_postings.extend(data.get("postings") or [])
            if data.get("error"):
                errors.append(data["error"])
        except ValueError:
            errors.append("Failed to parse fallback Adzuna tool output.")

    deduped = dedupe_postings(existing + new_postings)
    return {
        "postings": deduped,
        "errors": errors,
    }


def route_after_fetch(state: GraphState) -> Literal["broaden_search", "analyse"]:
    """Conditional edge: retry up to 2 times if too few postings were found."""
    postings_count = len(state.get("postings") or [])
    min_target = int(state.get("target_min_postings") or 15)
    retries = int(state.get("retry_count") or 0)

    if postings_count < min_target and retries < 2:
        return "broaden_search"
    return "analyse"


def broaden_search_node(state: GraphState) -> dict[str, Any]:
    """Widen the search plan after a low-volume fetch (max 2 retries)."""
    current_plan = state.get("search_plan") or {}
    retry_num = int(state.get("retry_count") or 0) + 1
    found = len(state.get("postings") or [])

    prompt = f"""Previous search returned only {found} unique postings (below target).
Broaden the search plan for retry #{retry_num} of 2.

Current plan: {json.dumps(current_plan)}
Original request: {state.get('role')} in {state.get('location')} (answers: {state.get('user_answers') or 'none'})

How to broaden:
- On retry 1: add broader/adjacent title variants and increase days_old to 60.
- On retry 2: broaden the location (e.g. metro/state or empty string '' for nationwide) and set days_old to 90.
Keep country_code accurate."""

    llm = get_llm().with_structured_output(SearchPlan)
    broader_plan: SearchPlan = llm.invoke(prompt)

    assumptions = list(state.get("assumptions") or [])
    assumptions.append(
        f"Retry {retry_num}/2: broadened search from {found} postings — {broader_plan.rationale or 'wider titles/window/location'}."
    )

    return {
        "search_plan": broader_plan.model_dump(),
        "retry_count": retry_num,
        "assumptions": assumptions,
    }



def analyse_node(state: GraphState) -> dict[str, Any]:
    """
    Compute deterministic pay/recency stats and analyse postings with Gemini
    in batches of up to 200 so prompts stay inside the context window.
    """
    postings = state.get("postings") or []
    plan = state.get("search_plan") or {}
    country_code = plan.get("country_code") or "us"

    comp_stats = compute_compensation_stats(postings, country_code=country_code)
    recency = compute_recency_stats(postings)

    assumptions = list(state.get("assumptions") or [])
    assumptions.extend(comp_stats.get("notes") or [])

    if not postings:
        assumptions.append("No relevant postings were returned; brief is directional only.")
        return {
            "comp_stats": {**comp_stats, "recency": recency},
            "batch_analyses": [],
            "merged_skills": [],
            "merged_employers": [],
            "assumptions": assumptions,
        }

    if len(postings) < int(state.get("target_min_postings") or 15):
        assumptions.append(
            f"Only {len(postings)} unique posting(s) found after {state.get('retry_count', 0)}/2 retries; insights carry lower confidence."
        )

    skill_totals: dict[str, int] = {}
    employer_totals: dict[str, int] = {}
    batch_results: list[dict[str, Any]] = []
    llm = get_llm().with_structured_output(BatchAnalysis)

    for start in range(0, len(postings), BATCH_SIZE):
        batch = postings[start : start + BATCH_SIZE]
        compact = [
            {
                "title": p.get("title", ""),
                "company": p.get("company", ""),
                "location": p.get("location", ""),
                "description": (p.get("description") or "")[:450],
            }
            for p in batch
        ]
        prompt = f"""Analyse this batch of {len(batch)} real job postings for {state.get('role')} in {state.get('location')}.

Rules:
- Count each skill AT MOST ONCE per posting.
- Merge obvious spelling variants into one canonical name (e.g. "Postgres" + "PostgreSQL" -> "PostgreSQL", "JS" + "JavaScript" -> "JavaScript", "PowerBI" + "Power BI" -> "Power BI").
- Return the top 15 skills and top 10 hiring employers in this batch.
- Keep counts strictly <= {len(batch)}.

Postings JSON:
{json.dumps(compact, ensure_ascii=False)}"""

        result: BatchAnalysis = llm.invoke(prompt)
        batch_results.append(result.model_dump())

        for sc in result.skills:
            key = sc.skill.strip()
            skill_totals[key] = skill_totals.get(key, 0) + int(sc.count)
        for ec in result.top_employers:
            key = ec.employer.strip()
            employer_totals[key] = employer_totals.get(key, 0) + int(ec.count)

    merged_skills = [
        {"skill": k, "count": min(v, len(postings))}
        for k, v in sorted(skill_totals.items(), key=lambda x: x[1], reverse=True)[:15]
    ]
    merged_employers = [
        {"employer": k, "count": min(v, len(postings))}
        for k, v in sorted(employer_totals.items(), key=lambda x: x[1], reverse=True)[:10]
    ]

    return {
        "comp_stats": {**comp_stats, "recency": recency},
        "batch_analyses": batch_results,
        "merged_skills": merged_skills,
        "merged_employers": merged_employers,
        "assumptions": assumptions,
    }


def write_brief_node(state: GraphState) -> dict[str, Any]:
    """Generate the final structured MarketBrief (JSON + rendered Markdown)."""
    postings = state.get("postings") or []
    comp_stats = state.get("comp_stats") or {}
    merged_skills = state.get("merged_skills") or []
    merged_employers = state.get("merged_employers") or []
    assumptions = list(state.get("assumptions") or [])
    errors = state.get("errors") or []

    if errors:
        assumptions.extend([f"Tool warning: {e}" for e in errors[:3]])

    prompt = f"""You are a senior talent market analyst writing a client-ready brief for a Joveo CSM.
Use ONLY the evidence below — do not invent numbers or salaries.

Role: {state.get('role')}
Location: {state.get('location')}
Seniority: {state.get('seniority') or 'not specified'}
Work mode: {state.get('work_mode') or 'not specified'}

Evidence:
- Total unique postings analysed: {len(postings)}
- Retries used: {state.get('retry_count', 0)} / 2
- Recency buckets: {json.dumps(comp_stats.get('recency', {}))}
- Compensation stats (annual, {comp_stats.get('currency', 'USD')}): {json.dumps({k: v for k, v in comp_stats.items() if k != 'recency'})}
- Top hiring employers: {json.dumps(merged_employers)}
- Top skills (count = postings mentioning skill): {json.dumps(merged_skills)}
- Clarifying questions asked: {json.dumps(state.get('clarifying_questions') or [])}
- User answers: {state.get('user_answers') or 'none'}
- Assumptions/warnings: {json.dumps(assumptions)}

Confidence tag thresholds (MUST follow strictly):
- High: >= 20 relevant postings (and >= 5 with disclosed pay for Compensation insights)
- Medium: 8-19 relevant postings (or 3-4 with disclosed pay for Compensation insights)
- Low: < 8 relevant postings (or < 3 with disclosed pay for Compensation insights)

Requirements:
- Summary: 2-3 crisp sentences tailored to this role and location.
- Insights: 3-6 specific findings covering Demand & Volume, Compensation, and Skills, each with exact posting_count and confidence tag.
- Recommendations: suggested job title, realistic salary band in one currency/period (or caveat if pay data is sparse), and 5-8 top skills to lead the JD.
- Hiring outlook: exactly one of 'Favourable', 'Competitive', or 'Hard to fill' with a one-line reason.
- Run notes: include questions asked, answers given, postings analysed={len(postings)}, retries used={state.get('retry_count', 0)}, and key assumptions."""

    llm = get_llm().with_structured_output(MarketBrief)
    brief: MarketBrief = llm.invoke(prompt)

    # Ensure deterministic run_notes fields always match actual graph state
    brief.run_notes.postings_analysed = len(postings)
    brief.run_notes.retries_used = int(state.get("retry_count") or 0)
    brief.run_notes.questions_asked = list(state.get("clarifying_questions") or [])
    brief.run_notes.answers_given = state.get("user_answers") or ""

    brief_dict = brief.model_dump()
    markdown = render_brief_markdown(brief_dict)

    return {
        "market_brief": brief_dict,
        "brief_markdown": markdown,
    }


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_graph(checkpointer: MemorySaver | None = None):
    """Compile the full StateGraph with MemorySaver for pause/resume."""
    builder = StateGraph(GraphState)

    builder.add_node("intake", intake_node)
    builder.add_node("check_clarity", check_clarity_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyse", analyse_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "check_clarity")
    builder.add_conditional_edges(
        "check_clarity",
        route_after_clarity,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden_search": "broaden_search", "analyse": "analyse"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
