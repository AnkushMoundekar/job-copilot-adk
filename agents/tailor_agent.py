"""Google ADK resume-tailoring agent that produces factual, JD-aligned application materials."""

from google.adk.agents import LlmAgent
from pydantic import BaseModel, Field

from agents._runner import run_structured_agent


class TailoredApplication(BaseModel):
    """Tailored resume summary, project bullets, and screening answers."""

    tailored_summary: str = Field(
        description=(
            "A 3-line professional summary tailored to the target job description "
            "and strictly grounded in the master profile."
        ),
    )
    tailored_bullets: list[str] = Field(
        description=(
            "Top 4-5 project/experience bullets reordered and phrased to highlight "
            "relevant Python, FastAPI, Google ADK, RAG, or backend skills without "
            "inventing metrics, tools, or employers."
        ),
    )
    screening_answers: dict[str, str] = Field(
        description=(
            "Concise answers keyed by: notice_period, current_location, "
            "willing_to_relocate, work_authorization, expected_ctc, and "
            "relevant_experience_summary, strictly grounded in master_profile.md."
        ),
    )


TAILOR_INSTRUCTION = """You are a factual technical resume editor. Given a target Job Description and the Candidate Master Profile, generate tailored application materials matching the output schema.

Strict grounding rules:
- NEVER invent employers, job titles, dates, certifications, or fabricated numeric metrics.
- `tailored_summary`: Write a crisp 3-line professional summary tailored to the JD using only facts from the master profile.
- `tailored_bullets`: Select and reorder the top 4-5 most relevant project/experience bullets from the master profile, phrasing them to emphasize Python, FastAPI, PostgreSQL/SQLite, Google ADK, RAG, or backend systems architecture relevant to the JD.
- `screening_answers`: Provide concise string values for exactly these keys:
  - `notice_period`
  - `current_location`
  - `willing_to_relocate`
  - `work_authorization`
  - `expected_ctc`
  - `relevant_experience_summary`
  Use the values or placeholders from the master profile faithfully without fabricating personal details."""

tailor_agent = LlmAgent(
    name="resume_tailor",
    model="gemini-4-hydrogen",
    description="Tailors resume summaries, project bullets, and screening answers to a JD.",
    instruction=TAILOR_INSTRUCTION,
    output_schema=TailoredApplication,
)


async def tailor_for_job(jd_text: str, profile_text: str) -> TailoredApplication:
    """Generate tailored resume content and screening answers for an approved job."""
    prompt = (
        "Tailor the candidate's summary, top bullets, and screening answers for the "
        "following job description.\n\n"
        "=== CANDIDATE PROFILE ===\n"
        f"{profile_text}\n\n"
        "=== JOB DESCRIPTION ===\n"
        f"{jd_text}"
    )
    return await run_structured_agent(
        agent=tailor_agent,
        prompt=prompt,
        schema=TailoredApplication,
        app_name="resume_tailor_app",
    )
