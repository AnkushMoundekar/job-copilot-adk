"""SQLite persistence and deduplication tools for job applications."""

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

DEFAULT_DB_PATH = "data/applications.db"


def _utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _normalize_text(value: str) -> str:
    """Lowercase and collapse whitespace for deterministic comparisons."""
    return " ".join((value or "").strip().lower().split())


def _connect(db_path: str) -> sqlite3.Connection:
    """Ensure the parent directory exists and open a SQLite connection."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _update_fields(
    job_hash: str,
    fields: dict[str, Any],
    db_path: str,
) -> dict[str, Any]:
    """Update specific columns for an existing application row."""
    payload = {**fields, "updated_at": _utc_now()}
    assignments = ", ".join(f"{column} = ?" for column in payload)
    values = [*payload.values(), job_hash]

    with closing(_connect(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                f"UPDATE applications SET {assignments} WHERE job_hash = ?",
                values,
            )

    if cursor.rowcount == 0:
        return {"status": "not_found", "job_hash": job_hash}

    result: dict[str, Any] = {"status": "updated", "job_hash": job_hash}
    if "status" in fields:
        result["application_status"] = fields["status"]
    return result


def compute_job_hash(company: str, title: str, url: str) -> str:
    """Compute a deterministic SHA-256 hex digest for a job posting.

    Normalizes casing and whitespace across company, title, and URL so
    identical postings discovered across runs produce the same hash.
    """
    canonical = "|".join(
        [
            _normalize_text(company),
            _normalize_text(title),
            _normalize_text(url),
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Initialize the SQLite database and create the applications table if needed."""
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS applications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_hash TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    company TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    url TEXT NOT NULL,
                    jd_text TEXT,
                    match_score INTEGER,
                    match_reasoning TEXT,
                    tailored_resume_path TEXT,
                    screening_answers_json TEXT,
                    status TEXT NOT NULL DEFAULT 'DISCOVERED',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )


def is_job_seen(job_hash: str, db_path: str = DEFAULT_DB_PATH) -> bool:
    """Return True if a job with the given job_hash already exists in the database."""
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT 1 FROM applications WHERE job_hash = ? LIMIT 1",
            (job_hash,),
        ).fetchone()
    return row is not None


def save_discovered_job(
    title: str,
    company: str,
    platform: str,
    url: str,
    jd_text: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict:
    """Save a newly discovered job if its hash is not already present.

    Returns a dictionary indicating whether the job was inserted or skipped
    as a duplicate, along with its computed job_hash.
    """
    job_hash = compute_job_hash(company=company, title=title, url=url)
    now = _utc_now()

    with closing(_connect(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO applications (
                    job_hash,
                    title,
                    company,
                    platform,
                    url,
                    jd_text,
                    status,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'DISCOVERED', ?, ?)
                """,
                (job_hash, title, company, platform, url, jd_text, now, now),
            )

    if cursor.rowcount == 0:
        return {"status": "duplicate", "job_hash": job_hash}
    return {"status": "inserted", "job_hash": job_hash}


def update_match_result(
    job_hash: str,
    match_score: int,
    match_reasoning: str,
    is_relevant: bool,
    db_path: str = DEFAULT_DB_PATH,
) -> dict:
    """Record match evaluation for a job and set status to SCORED or REJECTED."""
    next_status = "SCORED" if is_relevant else "REJECTED"
    return _update_fields(
        job_hash=job_hash,
        fields={
            "match_score": match_score,
            "match_reasoning": match_reasoning,
            "status": next_status,
        },
        db_path=db_path,
    )


def save_tailored_materials(
    job_hash: str,
    tailored_resume_path: str,
    screening_answers: dict,
    db_path: str = DEFAULT_DB_PATH,
) -> dict:
    """Save tailored resume path and screening answers, setting status to TAILORED."""
    return _update_fields(
        job_hash=job_hash,
        fields={
            "tailored_resume_path": tailored_resume_path,
            "screening_answers_json": json.dumps(screening_answers),
            "status": "TAILORED",
        },
        db_path=db_path,
    )


def update_application_status(
    job_hash: str,
    status: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict:
    """Update the application status for a tracked job."""
    return _update_fields(
        job_hash=job_hash,
        fields={"status": status},
        db_path=db_path,
    )


def get_jobs_by_status(
    status: str,
    limit: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict]:
    """Return job application records matching the given status.

    When ``limit`` is provided, returns up to ``limit`` rows ordered oldest-first
    (``ORDER BY id ASC LIMIT ?``) for deterministic FIFO batch processing.
    """
    if limit is not None and limit <= 0:
        return []

    with closing(_connect(db_path)) as conn:
        if limit is not None:
            rows = conn.execute(
                """
                SELECT * FROM applications
                WHERE status = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM applications
                WHERE status = ?
                ORDER BY updated_at DESC, id DESC
                """,
                (status,),
            ).fetchall()
    return [dict(row) for row in rows]


def count_jobs_by_status(db_path: str = DEFAULT_DB_PATH) -> dict[str, int]:
    """Return a mapping of application status to row count."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM applications GROUP BY status"
        ).fetchall()
    return {row["status"]: int(row["cnt"]) for row in rows}


def _extract_location_snippet(jd_text: str | None) -> str:
    """Extract a concise location hint from job description text when available."""
    text = (jd_text or "").strip()
    if not text:
        return "Unspecified"

    loc_line = re.search(
        r"(?:location|locations|based in|office)\s*[:\-]\s*([^\n|;]{2,60})",
        text,
        flags=re.IGNORECASE,
    )
    if loc_line:
        return " ".join(loc_line.group(1).split())

    known_places = (
        "Bengaluru",
        "Bangalore",
        "Hyderabad",
        "Pune",
        "Mumbai",
        "Chennai",
        "Gurugram",
        "Gurgaon",
        "Noida",
        "Delhi",
        "Nagpur",
        "India",
        "Remote",
        "Hybrid",
    )
    found = [place for place in known_places if re.search(rf"\b{place}\b", text, re.IGNORECASE)]
    if found:
        return ", ".join(found[:3])
    return "Unspecified"


def list_discovered_jobs(
    limit: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict]:
    """Return DISCOVERED jobs ordered by id ASC with a concise location snippet."""
    if limit is not None and limit <= 0:
        return []

    query = """
        SELECT id, job_hash, title, company, platform, url, jd_text, created_at
        FROM applications
        WHERE status = 'DISCOVERED'
        ORDER BY id ASC
    """
    params: tuple[Any, ...] = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (limit,)

    with closing(_connect(db_path)) as conn:
        rows = conn.execute(query, params).fetchall()

    results: list[dict] = []
    for row in rows:
        item = dict(row)
        item["location"] = _extract_location_snippet(item.get("jd_text"))
        results.append(item)
    return results


def dismiss_jobs(
    job_hashes: list[str] | None = None,
    job_ids: list[int] | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """Mark matching DISCOVERED jobs as DISMISSED and return the updated row count."""
    hashes = [h.strip() for h in (job_hashes or []) if h and h.strip()]
    ids = [int(i) for i in (job_ids or []) if i is not None]
    if not hashes and not ids:
        return 0

    clauses: list[str] = []
    params: list[Any] = [_utc_now()]
    if hashes:
        placeholders = ", ".join("?" for _ in hashes)
        clauses.append(f"job_hash IN ({placeholders})")
        params.extend(hashes)
    if ids:
        placeholders = ", ".join("?" for _ in ids)
        clauses.append(f"id IN ({placeholders})")
        params.extend(ids)

    where_match = " OR ".join(clauses)
    sql = (
        f"UPDATE applications SET status = 'DISMISSED', updated_at = ? "
        f"WHERE status = 'DISCOVERED' AND ({where_match})"
    )
    with closing(_connect(db_path)) as conn:
        with conn:
            cursor = conn.execute(sql, params)
    return int(cursor.rowcount)


def bulk_dismiss_by_filter(
    exclude_title_keywords: list[str] | None = None,
    require_location_keywords: list[str] | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """Dismiss DISCOVERED jobs matching excluded title words or missing required locations."""
    exclude_terms = [
        kw.strip().lower() for kw in (exclude_title_keywords or []) if kw and kw.strip()
    ]
    location_terms = [
        kw.strip().lower() for kw in (require_location_keywords or []) if kw and kw.strip()
    ]
    if not exclude_terms and not location_terms:
        return 0

    india_aliases = (
        "india",
        "bengaluru",
        "bangalore",
        "pune",
        "hyderabad",
        "mumbai",
        "chennai",
        "noida",
        "gurgaon",
        "gurugram",
        "delhi",
        "nagpur",
    )

    jobs = list_discovered_jobs(db_path=db_path)
    to_dismiss: list[int] = []
    for job in jobs:
        title_lower = (job.get("title") or "").lower()
        haystack = f"{job.get('title') or ''}\n{job.get('jd_text') or ''}".lower()

        if exclude_terms and any(term in title_lower for term in exclude_terms):
            to_dismiss.append(job["id"])
            continue

        if location_terms:
            matched_loc = any(
                (
                    any(alias in haystack for alias in india_aliases)
                    if term == "india"
                    else term in haystack
                )
                for term in location_terms
            )
            if not matched_loc:
                to_dismiss.append(job["id"])

    return dismiss_jobs(job_ids=to_dismiss, db_path=db_path)


def clear_discovered_jobs(db_path: str = DEFAULT_DB_PATH) -> int:
    """Delete all unprocessed rows with status 'DISCOVERED' and return deleted count."""
    with closing(_connect(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                "DELETE FROM applications WHERE status = 'DISCOVERED'"
            )
    return int(cursor.rowcount)


if __name__ == "__main__":
    import tempfile

    # Ensure the default production database schema is initialized.
    init_db()

    with tempfile.TemporaryDirectory() as tmp_dir:
        test_db = str(Path(tmp_dir) / "data" / "applications.db")
        init_db(test_db)

        first_insert = save_discovered_job(
            title="Senior AI Engineer",
            company="Acme AI",
            platform="JSearch",
            url="https://example.com/jobs/123",
            jd_text="Build multi-agent systems with Google ADK and Python.",
            db_path=test_db,
        )
        print("First insert:", first_insert)
        assert first_insert["status"] == "inserted"

        job_hash = first_insert["job_hash"]
        assert is_job_seen(job_hash, db_path=test_db) is True

        # Verify normalization makes casing/whitespace variations map to the same hash.
        duplicate_insert = save_discovered_job(
            title="  senior  ai engineer ",
            company="ACME AI",
            platform="JSearch",
            url="HTTPS://EXAMPLE.COM/jobs/123 ",
            jd_text="Duplicate posting text.",
            db_path=test_db,
        )
        print("Duplicate insert:", duplicate_insert)
        assert duplicate_insert["status"] == "duplicate"
        assert duplicate_insert["job_hash"] == job_hash

        match_update = update_match_result(
            job_hash=job_hash,
            match_score=92,
            match_reasoning="Strong Python and ADK experience.",
            is_relevant=True,
            db_path=test_db,
        )
        print("Match update:", match_update)
        assert match_update["application_status"] == "SCORED"

        tailored_update = save_tailored_materials(
            job_hash=job_hash,
            tailored_resume_path="data/resumes/acme_ai.pdf",
            screening_answers={"years_python": "5", "work_auth": "Yes"},
            db_path=test_db,
        )
        print("Tailored update:", tailored_update)
        assert tailored_update["application_status"] == "TAILORED"

        status_update = update_application_status(
            job_hash=job_hash,
            status="APPLIED",
            db_path=test_db,
        )
        print("Status update:", status_update)
        assert status_update["application_status"] == "APPLIED"

        applied_jobs = get_jobs_by_status("APPLIED", db_path=test_db)
        print("Applied jobs:", json.dumps(applied_jobs, indent=2))
        assert len(applied_jobs) == 1
        assert applied_jobs[0]["job_hash"] == job_hash
        assert applied_jobs[0]["match_score"] == 92

    print("Self-test passed successfully.")
