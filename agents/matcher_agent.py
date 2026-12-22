"""Google ADK job-matching agent that scores job descriptions against the candidate profile."""

from google.adk.agents import LlmAgent
from pydantic import BaseModel, Field

from agents._runner import run_structured_agent


class MatchResult(BaseModel):
    """Structured relevance and skill-gap evaluation for a job posting."""

    score: int = Field(
        ge=0,
        le=100,
        description="Overall technical fit score from 0 to 100.",
    )
    is_relevant: bool = Field(
        description=(
            "True ONLY if score >= 70 AND the role is Python Backend, AI/LLM, "
            "or Agentic AI engineering. Strictly False for pure SAP functional roles."
        ),
    )
    matched_skills: list[str] = Field(
        default_factory=list,
        description="Skills from the candidate profile matching the job description.",
    )
    missing_skills: list[str] = Field(
        default_factory=list,
        description="Required or preferred skills in the JD missing from the profile.",
    )
    reasoning: str = Field(
        description="Concise 2-3 sentence justification for the score and decision.",
    )


MATCHER_INSTRUCTION = """You are a strict technical recruiting evaluator for a candidate transitioning into Python Backend, AI/LLM, and Agentic AI engineering roles.

Compare the provided Job Description against the Candidate Master Profile and return a structured JSON evaluation matching the schema:
1. Score from 0 to 100 based on overlap with Python backend, FastAPI, SQL/PostgreSQL/SQLite, Google ADK, LLM/RAG pipelines, Playwright automation, and software engineering projects.
2. Set `is_relevant` to `true` ONLY IF `score >= 70` AND the role is genuinely a Python Backend, AI/LLM, or Agentic AI engineering position.
3. Strictly set `is_relevant` to `false` (and assign a low score below 40) for pure SAP functional, SAP SD consulting, or non-engineering ERP configuration/support roles, even though the candidate's current experience includes SAP SD.
4. List concrete `matched_skills` and `missing_skills`.
5. Write a concise 2-3 sentence `reasoning` summarizing fit and key gaps."""

matcher_agent = LlmAgent(
    name="job_matcher",
    model="gemini-4-hydrogen",
    description="Scores job descriptions for relevance against the candidate profile.",
    instruction=MATCHER_INSTRUCTION,
    output_schema=MatchResult,
)


async def evaluate_job(jd_text: str, profile_text: str) -> MatchResult:
    """Evaluate a job description against the candidate profile using matcher_agent."""
    prompt = (
        "Evaluate the following job posting against the candidate profile.\n\n"
        "=== CANDIDATE PROFILE ===\n"
        f"{profile_text}\n\n"
        "=== JOB DESCRIPTION ===\n"
        f"{jd_text}"
    )
    result = await run_structured_agent(
        agent=matcher_agent,
        prompt=prompt,
        schema=MatchResult,
        app_name="job_matcher_app",
    )
    if result.score < 70 and result.is_relevant:
        result.is_relevant = False
    return result
