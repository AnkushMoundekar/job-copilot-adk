"""Pipeline orchestrating job evaluation and tailored material generation."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from dotenv import load_dotenv

from agents.matcher_agent import evaluate_job
from agents.tailor_agent import tailor_for_job
from tools.db_tools import (
    DEFAULT_DB_PATH,
    count_jobs_by_status,
    get_jobs_by_status,
    save_tailored_materials,
    update_match_result,
)
from tools.profile_tools import (
    DEFAULT_PROFILE_PATH,
    load_master_profile,
    save_tailored_resume,
)

T = TypeVar("T")
TRANSIENT_ERROR_MARKERS = (
    "ReadError",
    "ConnectError",
    "TimeoutException",
    "429",
    "RESOURCE_EXHAUSTED",
    "503",
    "504",
)


def _is_transient_error(exc: BaseException) -> bool:
    """Return True if an exception or its cause chain matches a transient error."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        haystack = f"{type(current).__name__}: {current}"
        if any(marker in haystack for marker in TRANSIENT_ERROR_MARKERS):
            return True
        current = current.__cause__ or current.__context__
    return False


async def run_with_retry(
    coro_factory: Callable[[], Awaitable[T]],
    max_retries: int = 3,
    base_delay: float = 3.0,
) -> T:
    """Run an async operation with exponential backoff on transient network/API errors."""
    for attempt in range(max_retries + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            if attempt >= max_retries or not _is_transient_error(exc):
                raise
            delay = base_delay * (2**attempt)
            print(
                f"  [Retry {attempt + 1}/{max_retries}] Transient error ({type(exc).__name__}); "
                f"waiting {delay:.0f}s..."
            )
            await asyncio.sleep(delay)

    raise RuntimeError("Retry loop exited unexpectedly.")


async def process_discovered_jobs(
    batch_size: int = 10,
    delay_seconds: float = 1.0,
    db_path: str = DEFAULT_DB_PATH,
    profile_path: str = DEFAULT_PROFILE_PATH,
) -> dict[str, int]:
    """Evaluate up to ``batch_size`` DISCOVERED jobs and tailor materials for matches.

    Returns a summary dictionary with ``processed``, ``approved``, ``rejected``,
    and ``remaining_discovered`` counts.
    """
    profile_text = load_master_profile(profile_path=profile_path)
    discovered_jobs = get_jobs_by_status(
        "DISCOVERED",
        limit=batch_size,
        db_path=db_path,
    )

    processed = 0
    approved = 0
    rejected = 0
    total_in_batch = len(discovered_jobs)

    for idx, job in enumerate(discovered_jobs, start=1):
        job_id = job.get("id", "?")
        job_hash = job["job_hash"]
        title = job["title"]
        company = job["company"]
        jd_text = job.get("jd_text") or ""

        print(f"[{idx}/{total_in_batch}] Evaluating: {title} @ {company}...")

        try:
            match = await run_with_retry(
                lambda jd=jd_text: evaluate_job(jd_text=jd, profile_text=profile_text)
            )
            update_match_result(
                job_hash=job_hash,
                match_score=match.score,
                match_reasoning=match.reasoning,
                is_relevant=match.is_relevant,
                db_path=db_path,
            )
            processed += 1

            if match.is_relevant and match.score >= 70:
                tailored = await run_with_retry(
                    lambda jd=jd_text: tailor_for_job(jd_text=jd, profile_text=profile_text)
                )
                resume_path = save_tailored_resume(
                    job_hash=job_hash,
                    company=company,
                    role_title=title,
                    tailored_summary=tailored.tailored_summary,
                    tailored_bullets=tailored.tailored_bullets,
                    profile_path=profile_path,
                )
                save_tailored_materials(
                    job_hash=job_hash,
                    tailored_resume_path=resume_path,
                    screening_answers=tailored.screening_answers,
                    db_path=db_path,
                )
                approved += 1
            else:
                rejected += 1
        except Exception as exc:
            print(f"[Error] Skipping job {job_id} after retries: {exc}")

        if delay_seconds > 0 and idx < total_in_batch:
            await asyncio.sleep(delay_seconds)

    remaining_discovered = count_jobs_by_status(db_path=db_path).get("DISCOVERED", 0)
    return {
        "processed": processed,
        "approved": approved,
        "rejected": rejected,
        "remaining_discovered": remaining_discovered,
    }


def _print_results(summary: dict[str, int], db_path: str = DEFAULT_DB_PATH) -> None:
    """Print pipeline summary counts and per-job outcomes."""
    print("Pipeline summary:", summary)
    for status in ("TAILORED", "REJECTED"):
        jobs: list[dict[str, Any]] = get_jobs_by_status(status, db_path=db_path)
        for job in jobs:
            print(
                f"- [{job['status']}] {job['title']} @ {job['company']} "
                f"| score={job.get('match_score')} "
                f"| resume={job.get('tailored_resume_path') or 'N/A'}"
            )


if __name__ == "__main__":
    load_dotenv()
    result_summary = asyncio.run(process_discovered_jobs())
    _print_results(result_summary)
