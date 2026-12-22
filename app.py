"""FastAPI web dashboard backend wrapping the job search and HITL application pipeline."""

import asyncio
from contextlib import asynccontextmanager, closing
from pathlib import Path
import sqlite3
from typing import Any, Literal

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from agents.pipeline import process_discovered_jobs
from tools.browser_bridge import prefill_application
from tools.db_tools import (
    DEFAULT_DB_PATH,
    bulk_dismiss_by_filter,
    clear_discovered_jobs,
    count_jobs_by_status,
    dismiss_jobs,
    get_jobs_by_status,
    init_db,
    list_discovered_jobs,
    update_application_status,
)
from tools.job_discovery import discover_and_store_jobs
from tools.profile_tools import DEFAULT_PROFILE_PATH, load_master_profile

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATUS_KEYS = (
    "DISCOVERED",
    "TAILORED",
    "PREFILLED_PENDING_REVIEW",
    "APPLIED",
    "REJECTED",
    "SKIPPED",
    "DISMISSED",
)


class DiscoverRequest(BaseModel):
    """Request payload for job discovery."""

    boards: list[str] = Field(default_factory=list)
    lever: list[str] = Field(default_factory=list)
    ashby: list[str] = Field(default_factory=list)
    workday: list[str] = Field(default_factory=list)
    naukri_query: str | None = None
    linkedin_query: str | None = None
    keywords: list[str] = Field(default_factory=list)
    location: str | None = None
    max_age_days: int = Field(default=7, ge=1, le=90)
    use_sample: bool = False
    jsearch_query: str | None = None


class ProcessRequest(BaseModel):
    """Request payload for batch Gemini evaluation and resume tailoring."""

    batch_size: int = Field(default=10, ge=1, le=200)
    delay_seconds: float = Field(default=1.0, ge=0.0, le=30.0)


class StatusUpdateRequest(BaseModel):
    """Request payload for updating an application's status."""

    status: Literal["APPLIED", "SKIPPED", "PREFILLED_PENDING_REVIEW"]


class ProfileUpdateRequest(BaseModel):
    """Request payload for saving edits to data/master_profile.md."""

    content: str = Field(min_length=1)


class DismissJobsRequest(BaseModel):
    """Request payload for dismissing selected DISCOVERED jobs."""

    job_hashes: list[str] = Field(default_factory=list)


class BulkFilterRequest(BaseModel):
    """Request payload for bulk dismissing DISCOVERED jobs via keyword filters."""

    exclude_title_keywords: list[str] = Field(default_factory=list)
    require_location_keywords: list[str] = Field(default_factory=list)


def _get_job_by_hash(
    job_hash: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Look up a single job record by job_hash."""
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM applications WHERE job_hash = ? LIMIT 1",
            (job_hash,),
        ).fetchone()
    return dict(row) if row else None


def _get_all_jobs(limit: int, db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return up to ``limit`` job records ordered most-recently-updated first."""
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT * FROM applications
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def _run_prefill_worker(job: dict[str, Any]) -> None:
    """Execute the Playwright HITL pre-filler in a worker thread."""
    try:
        new_status = prefill_application(job)
    except EOFError:
        # Stdin may be closed under background/non-interactive runners; keep status pending review.
        update_application_status(job["job_hash"], "PREFILLED_PENDING_REVIEW")
        return
    except Exception as exc:
        print(f"[Error] Browser prefill failed for {job.get('job_hash')}: {exc}")
        return

    update_application_status(job["job_hash"], new_status)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema on server startup."""
    init_db()
    yield


app = FastAPI(
    title="Job Search & HITL Application Assistant",
    lifespan=lifespan,
)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request) -> HTMLResponse:
    """Render the single-page dashboard UI."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/stats")
async def api_stats() -> dict[str, int]:
    """Return application counts grouped by canonical status."""
    init_db()
    counts = count_jobs_by_status()
    return {status: counts.get(status, 0) for status in STATUS_KEYS}


@app.get("/api/jobs")
async def api_jobs(
    status: str = Query(default="TAILORED"),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    """Return jobs filtered by status (or all jobs when status=ALL)."""
    init_db()
    normalized = status.strip().upper()
    if normalized == "ALL":
        jobs = _get_all_jobs(limit=limit)
    elif normalized == "DISCOVERED":
        jobs = list_discovered_jobs(limit=limit)
    else:
        jobs = get_jobs_by_status(normalized)[:limit]
    return {"status": normalized, "count": len(jobs), "jobs": jobs}


@app.post("/api/discover")
async def api_discover(payload: DiscoverRequest) -> dict[str, int]:
    """Run job discovery across configured ATS, Playwright, or sample sources."""
    boards = [b.strip() for b in payload.boards if b and b.strip()]
    lever = [c.strip() for c in payload.lever if c and c.strip()]
    ashby = [a.strip() for a in payload.ashby if a and a.strip()]
    workday = [w.strip() for w in payload.workday if w and w.strip()]
    keywords = [k.strip() for k in payload.keywords if k and k.strip()]
    naukri_query = (payload.naukri_query or "").strip() or None
    linkedin_query = (payload.linkedin_query or "").strip() or None
    location = (payload.location or "").strip() or None

    return await asyncio.to_thread(
        discover_and_store_jobs,
        use_sample=payload.use_sample,
        greenhouse_boards=boards or None,
        lever_companies=lever or None,
        ashby_boards=ashby or None,
        workday_urls=workday or None,
        naukri_query=naukri_query,
        linkedin_query=linkedin_query,
        keywords=keywords or None,
        jsearch_query=payload.jsearch_query,
        location=location,
        max_age_days=payload.max_age_days,
    )


@app.post("/api/process")
async def api_process(payload: ProcessRequest) -> dict[str, int]:
    """Evaluate a batch of DISCOVERED jobs and tailor materials for strong matches."""
    try:
        return await process_discovered_jobs(
            batch_size=payload.batch_size,
            delay_seconds=payload.delay_seconds,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/jobs/{job_hash}/prefill")
async def api_prefill_job(job_hash: str) -> dict[str, str]:
    """Launch Playwright pre-filling in a background thread without blocking FastAPI."""
    job = _get_job_by_hash(job_hash)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, _run_prefill_worker, job)
    return {
        "status": "launched",
        "job_hash": job_hash,
        "message": "Playwright browser launched in background for manual review.",
    }


@app.patch("/api/jobs/{job_hash}/status")
async def api_update_status(
    job_hash: str,
    payload: StatusUpdateRequest,
) -> dict[str, Any]:
    """Update a tracked job's application status."""
    result = update_application_status(job_hash=job_hash, status=payload.status)
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail="Job not found.")
    return result


@app.get("/api/jobs/{job_hash}/resume")
async def api_get_resume(job_hash: str) -> dict[str, str]:
    """Read and return the tailored Markdown resume content for a job."""
    job = _get_job_by_hash(job_hash)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    resume_path_str = job.get("tailored_resume_path")
    if not resume_path_str:
        raise HTTPException(status_code=404, detail="No tailored resume saved for this job.")

    resume_path = Path(resume_path_str)
    if not resume_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Tailored resume file not found at '{resume_path_str}'.",
        )

    return {
        "job_hash": job_hash,
        "path": resume_path_str,
        "content": resume_path.read_text(encoding="utf-8"),
    }


@app.delete("/api/jobs/discovered")
async def api_clear_discovered() -> dict[str, int]:
    """Delete all unprocessed DISCOVERED rows from SQLite."""
    deleted = clear_discovered_jobs()
    return {"deleted": deleted}


@app.post("/api/jobs/dismiss")
async def api_dismiss_jobs(payload: DismissJobsRequest) -> dict[str, int]:
    """Dismiss selected DISCOVERED jobs so they are skipped by Gemini processing."""
    dismissed = dismiss_jobs(job_hashes=payload.job_hashes)
    remaining = count_jobs_by_status().get("DISCOVERED", 0)
    return {"dismissed": dismissed, "remaining_discovered": remaining}


@app.post("/api/jobs/bulk-filter")
async def api_bulk_filter_jobs(payload: BulkFilterRequest) -> dict[str, int]:
    """Bulk dismiss DISCOVERED jobs matching excluded titles or missing locations."""
    dismissed = bulk_dismiss_by_filter(
        exclude_title_keywords=payload.exclude_title_keywords or None,
        require_location_keywords=payload.require_location_keywords or None,
    )
    remaining = count_jobs_by_status().get("DISCOVERED", 0)
    return {"dismissed": dismissed, "remaining_discovered": remaining}


@app.get("/api/profile")
async def api_get_profile() -> dict[str, str]:
    """Return the contents of data/master_profile.md."""
    try:
        content = load_master_profile()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"path": DEFAULT_PROFILE_PATH, "content": content}


@app.put("/api/profile")
async def api_update_profile(payload: ProfileUpdateRequest) -> dict[str, Any]:
    """Overwrite data/master_profile.md with updated Markdown content."""
    profile_path = Path(DEFAULT_PROFILE_PATH)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(payload.content, encoding="utf-8")
    return {
        "status": "saved",
        "path": DEFAULT_PROFILE_PATH,
        "length": len(payload.content),
    }
