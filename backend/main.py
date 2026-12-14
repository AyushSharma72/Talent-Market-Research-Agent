import logging
import os
import uuid
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

# Load backend/.env first, then fall back to repo root .env if present
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv()

from graph import build_graph

logger = logging.getLogger(__name__)

app = FastAPI(title="Talent Market Scout Agent API", version="1.0.0")

# Read comma-separated allowed origins from CORS_ORIGINS for deployment

allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single shared checkpointer so paused threads survive between /start and /resume
checkpointer = MemorySaver()
graph = build_graph(checkpointer=checkpointer)


class StartRequest(BaseModel):
    role: str = Field(..., min_length=1, description="Target job role, e.g. 'Data Analyst'.")
    location: str = Field(..., min_length=1, description="Target location, e.g. 'Bangalore'.")
    seniority: Optional[str] = None
    work_mode: Optional[str] = None
    currency: Optional[str] = None


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1)
    answers: str = Field(default="", description="User's response to clarifying questions.")


# Formats raw LangGraph output (interrupt or completed brief) for API responses.
def _format_graph_result(thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """Convert raw LangGraph state/interrupt output into a clean API response."""
    if "__interrupt__" in result and result["__interrupt__"]:
        payload = result["__interrupt__"][0].value or {}
        return {
            "status": "interrupted",
            "thread_id": thread_id,
            "questions": payload.get("questions", []),
            "reasoning": payload.get("reasoning", ""),
        }

    raw_errors = result.get("errors") or []
    notice = None
    if raw_errors:
        logger.warning("Thread %s finished with tool warnings: %s", thread_id, raw_errors)
        notice = (
            "Some job data sources responded slowly or were temporarily unavailable. "
            "This brief is based on the postings that were successfully collected."
        )

    return {
        "status": "completed",
        "thread_id": thread_id,
        "market_brief": result.get("market_brief") or {},
        "brief_markdown": result.get("brief_markdown") or "",
        "partial_data": bool(raw_errors),
        "notice": notice,
    }


# Returns a simple status check confirming the API server is running.
@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


# Starts a new scouting thread and returns either clarifying questions or the final brief.
@app.post("/api/start")
def start_scout(req: StartRequest) -> dict[str, Any]:
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "role": req.role.strip(),
        "location": req.location.strip(),
        "seniority": (req.seniority or "").strip() or None,
        "work_mode": (req.work_mode or "").strip() or None,
        "currency": (req.currency or "").strip() or None,
    }

    try:
        result = graph.invoke(initial_state, config=config)
        return _format_graph_result(thread_id, result)
    except ValueError:
        logger.exception("Configuration or validation error on /api/start (thread=%s)", thread_id)
        raise HTTPException(
            status_code=503,
            detail="The scouting service is not fully configured right now. Please try again shortly.",
        )
    except Exception:
        logger.exception("Agent execution failed on /api/start (thread=%s)", thread_id)
        raise HTTPException(
            status_code=500,
            detail="We couldn't complete your market scout right now. Please try again in a moment.",
        )


# Resumes a paused thread with the user's clarifying answers and returns the final brief.
@app.post("/api/resume")
def resume_scout(req: ResumeRequest) -> dict[str, Any]:
    config = {"configurable": {"thread_id": req.thread_id.strip()}}

    try:
        # Check the thread actually exists before resuming
        state_snapshot = graph.get_state(config)
        if not state_snapshot or not state_snapshot.values:
            raise HTTPException(
                status_code=404,
                detail="Thread not found or expired. Please start a new search.",
            )

        result = graph.invoke(Command(resume=req.answers.strip()), config=config)
        return _format_graph_result(req.thread_id.strip(), result)
    except HTTPException:
        raise
    except ValueError:
        logger.exception("Configuration or validation error on /api/resume (thread=%s)", req.thread_id.strip())
        raise HTTPException(
            status_code=503,
            detail="The scouting service is not fully configured right now. Please start a new search shortly.",
        )
    except Exception:
        logger.exception("Agent resume failed on /api/resume (thread=%s)", req.thread_id.strip())
        raise HTTPException(
            status_code=500,
            detail="We couldn't resume your market brief right now. Please try again or start a new search.",
        )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
