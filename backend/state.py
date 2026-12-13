from typing import Any, Literal, Optional, TypedDict
from pydantic import BaseModel, Field

class ClarityCheck(BaseModel):
    """Determines whether a hiring request is specific enough to search."""
    is_clear: bool = Field(
        description="True if role and location are specific enough to gather relevant postings."
    )
    reasoning: str = Field(
        description="Short explanation of why the request is clear or ambiguous."
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty otherwise."
    )


class SearchPlan(BaseModel):
    """Structured search plan passed to the Adzuna job-fetching tool."""
    title_variants: list[str] = Field(
        description="2 to 4 job title variants to search (e.g. ['Data Analyst', 'BI Analyst'])."
    )
    location: str = Field(
        description="Location string for Adzuna 'where' filter (e.g. 'Bangalore', 'Austin, Texas')."
    )
    country_code: str = Field(
        description="2-letter Adzuna country code: us, gb, in, ca, au, de, fr, nl, sg, etc."
    )
    days_old: int = Field(
        default=30,
        ge=1,
        le=90,
        description="Max posting age in days."
    )
    target_postings: int = Field(
        default=50,
        ge=10,
        le=250,
        description="Desired number of unique relevant postings."
    )
    rationale: str = Field(
        default="",
        description="Brief reason for this search plan or broadening step."
    )


class SkillCount(BaseModel):
    skill: str = Field(description="Canonical skill name with spelling variants merged (e.g. 'PostgreSQL').")
    count: int = Field(ge=0, description="Number of postings mentioning this skill (counted once per posting).")


class EmployerCount(BaseModel):
    employer: str
    count: int = Field(ge=0)


class BatchAnalysis(BaseModel):
    """LLM analysis output for one batch of up to 200 postings."""
    postings_in_batch: int = Field(ge=0)
    top_employers: list[EmployerCount] = Field(default_factory=list)
    skills: list[SkillCount] = Field(default_factory=list)
    recency_summary: str = Field(default="")
    notes: str = Field(default="")


class Insight(BaseModel):
    """A single evidence-backed finding with confidence tag and posting count."""
    dimension: Literal["Demand & Volume", "Compensation", "Skills"]
    finding: str = Field(description="Concise, specific finding backed by numbers from the postings.")
    confidence: Literal["High", "Medium", "Low"]
    posting_count: int = Field(ge=0, description="Exact number of postings supporting this insight.")


class Recommendation(BaseModel):
    suggested_job_title: str = Field(description="Best job title to advertise based on market usage.")
    salary_band: str = Field(description="Recommended pay band in one currency and period, or caveat if sparse.")
    top_skills_for_jd: list[str] = Field(description="Top 5-8 skills to lead the job description with.")


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: str = Field(default="")
    postings_analysed: int = Field(ge=0)
    retries_used: int = Field(ge=0, le=2)
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured talent market brief returned as JSON and rendered to Markdown."""
    role: str
    location: str
    summary: str = Field(description="2-3 sentences summarizing the market for this role and location.")
    insights: list[Insight] = Field(description="3-6 findings spanning Demand, Compensation, and Skills.")
    recommendations: Recommendation
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One-line reason supporting the hiring outlook.")
    run_notes: RunNotes


# ---------------------------------------------------------------------------
# LangGraph Typed State Schema
# ---------------------------------------------------------------------------
# all fields are optional 
class GraphState(TypedDict, total=False):
    """
    Explicit typed state passed through every node in the LangGraph StateGraph.

    Request fields:
      role, location, seniority, work_mode, currency

    Clarification (HITL):
      is_clear, clarity_reasoning, clarifying_questions, user_answers, asked_once

    Search & fetching:
      search_plan, postings, retry_count, target_min_postings

    Analysis & output:
      comp_stats, batch_analyses, merged_skills, merged_employers,
      market_brief, brief_markdown

    Audit & fault tolerance:
      assumptions, errors
    """
    # Step 1: Intake
    role: str
    location: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]

    # Step 2: Human-in-the-loop clarification
    is_clear: bool
    clarity_reasoning: str
    clarifying_questions: list[str]
    user_answers: str
    asked_once: bool

    # Step 3: Planning & fetching
    search_plan: dict[str, Any]
    postings: list[dict[str, Any]]
    retry_count: int
    target_min_postings: int

    # Step 4: Analysis
    comp_stats: dict[str, Any]
    batch_analyses: list[dict[str, Any]]
    merged_skills: list[dict[str, Any]]
    merged_employers: list[dict[str, Any]]

    # Step 5: Final brief
    market_brief: dict[str, Any]
    brief_markdown: str

    # Transparency & error tracking
    assumptions: list[str]
    errors: list[str]

