import os
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from state import ClarityCheck, GraphState

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv()


def get_llm() -> ChatGoogleGenerativeAI:
    """Create the configured Gemini chat model."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or "your_gemini" in api_key.lower():
        raise ValueError("Missing GEMINI_API_KEY in backend/.env.")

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


def route_after_clarity(state: GraphState) -> Literal["clarify", "__end__"]:
    """Conditional edge: pause for user input if ambiguous, otherwise proceed."""
    if not state.get("is_clear", True) and not state.get("asked_once", False):
        return "clarify"
    return END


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


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_graph(checkpointer: MemorySaver | None = None):
    """Compile the Phase 2 StateGraph with MemorySaver for pause/resume."""
    builder = StateGraph(GraphState)

    builder.add_node("intake", intake_node)
    builder.add_node("check_clarity", check_clarity_node)
    builder.add_node("clarify", clarify_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "check_clarity")
    builder.add_conditional_edges(
        "check_clarity",
        route_after_clarity,
        {"clarify": "clarify", END: END},
    )
    builder.add_edge("clarify", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
