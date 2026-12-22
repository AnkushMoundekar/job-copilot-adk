"""Job discovery and ingestion tools across ATS APIs, Playwright scrapers, and offline samples."""

from datetime import datetime, timedelta, timezone
import html
from html.parser import HTMLParser
import os
import re
from typing import Any
from urllib.parse import quote_plus, urlparse, urlunparse

from dotenv import load_dotenv
import httpx
from playwright.sync_api import sync_playwright

from tools.db_tools import init_db, save_discovered_job

load_dotenv()

DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_USER_DATA_DIR = "./chrome_job_profile"
DEFAULT_KEYWORDS = ["python", "backend", "ai", "llm", "agent", "fastapi"]
INDIA_CITY_ALIASES = (
    "india",
    "bengaluru",
    "bangalore",
    "hyderabad",
    "pune",
    "mumbai",
    "navi mumbai",
    "thane",
    "chennai",
    "gurgaon",
    "gurugram",
    "noida",
    "delhi",
    "new delhi",
    "nagpur",
    "kolkata",
    "ahmedabad",
)


class _HTMLTextExtractor(HTMLParser):
    """Minimal HTMLParser subclass that extracts readable plain text."""

    _BLOCK_TAGS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"}

    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def _strip_html(raw_html: str) -> str:
    """Decode HTML entities and strip HTML tags into clean plain text."""
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html)
    parser = _HTMLTextExtractor()
    parser.feed(unescaped)
    parser.close()
    text = parser.get_text()
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _clean_url(raw_url: str) -> str:
    """Strip tracking query parameters and fragments from job posting URLs."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", "", ""))


def _matches_keywords(title: str, jd_text: str, keywords: list[str]) -> bool:
    """Return True if keywords is empty or any keyword appears in title or description."""
    normalized_keywords = [kw.strip().lower() for kw in keywords if kw and kw.strip()]
    if not normalized_keywords:
        return True
    haystack = f"{title}\n{jd_text}".lower()
    return any(kw in haystack for kw in normalized_keywords)


def _matches_location(job_location: str, location_filter: str | None) -> bool:
    """Return True if no location filter is set or the job location matches it."""
    if not location_filter or not location_filter.strip():
        return True
    loc_lower = (job_location or "").strip().lower()
    if not loc_lower:
        return False

    tokens = [t.strip().lower() for t in location_filter.split(",") if t.strip()]
    for token in tokens:
        if token == "india" and any(alias in loc_lower for alias in INDIA_CITY_ALIASES):
            return True
        if token in loc_lower:
            return True
    return False


def _is_within_max_age(
    published_at: str | int | float | None,
    max_age_days: int | None,
) -> bool:
    """Return True if max_age_days is unset or published_at falls within the window."""
    if max_age_days is None or max_age_days <= 0 or published_at is None:
        return True

    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    dt: datetime | None = None

    if isinstance(published_at, (int, float)):
        # Lever timestamps are epoch milliseconds.
        seconds = published_at / 1000.0 if published_at > 1e12 else float(published_at)
        dt = datetime.fromtimestamp(seconds, tz=timezone.utc)
    elif isinstance(published_at, str) and published_at.strip():
        raw = published_at.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return True

    return dt is None or dt >= cutoff


def _parse_relative_days(text: str) -> int | None:
    """Parse relative posting labels such as 'Posted Today' or '3 Days Ago'."""
    lowered = (text or "").lower()
    if "today" in lowered or "just" in lowered or "hour" in lowered:
        return 0
    if "yesterday" in lowered:
        return 1
    if "30+" in lowered:
        return 31
    match = re.search(r"(\d+)\s*\+?\s*day", lowered)
    if match:
        return int(match.group(1))
    return None


def _make_job_record(
    title: str,
    company: str,
    platform: str,
    url: str,
    jd_text: str,
) -> dict[str, str]:
    """Build a normalized job discovery dictionary."""
    return {
        "title": title.strip(),
        "company": company.strip(),
        "platform": platform,
        "url": url.strip(),
        "jd_text": jd_text.strip(),
    }


def _launch_persistent_context(
    playwright: Any,
    user_data_dir: str = DEFAULT_USER_DATA_DIR,
) -> Any:
    """Launch persistent Chromium context for Playwright scrapers."""
    launch_kwargs: dict[str, Any] = {
        "user_data_dir": user_data_dir,
        "headless": False,
        "args": ["--disable-blink-features=AutomationControlled"],
    }
    try:
        return playwright.chromium.launch_persistent_context(
            channel="chrome",
            **launch_kwargs,
        )
    except Exception:
        return playwright.chromium.launch_persistent_context(**launch_kwargs)


def fetch_greenhouse_jobs(
    board_tokens: list[str],
    keywords: list[str],
    location: str | None = None,
    max_age_days: int | None = None,
) -> list[dict[str, str]]:
    """Fetch and filter jobs from public Greenhouse job board APIs."""
    results: list[dict[str, str]] = []
    with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS, follow_redirects=True) as client:
        for token in board_tokens:
            clean_token = (token or "").strip()
            if not clean_token:
                continue
            endpoint = f"https://boards-api.greenhouse.io/v1/boards/{clean_token}/jobs"
            try:
                response = client.get(endpoint, params={"content": "true"})
                response.raise_for_status()
                payload = response.json()
            except (httpx.HTTPError, ValueError):
                continue

            for job in payload.get("jobs", []):
                title = job.get("title") or ""
                url = job.get("absolute_url") or ""
                company = job.get("company_name") or clean_token
                jd_text = _strip_html(job.get("content") or "")
                job_loc = (job.get("location") or {}).get("name") or ""
                updated_at = job.get("updated_at")

                if not title or not url:
                    continue
                if not _matches_location(job_loc, location):
                    continue
                if not _is_within_max_age(updated_at, max_age_days):
                    continue
                if _matches_keywords(title, jd_text, keywords):
                    results.append(
                        _make_job_record(
                            title=title,
                            company=company,
                            platform="Greenhouse",
                            url=url,
                            jd_text=jd_text,
                        )
                    )
    return results


def _extract_lever_jd(posting: dict[str, Any]) -> str:
    """Assemble plain-text description and requirement lists from a Lever posting."""
    parts: list[str] = []
    desc = posting.get("descriptionPlain") or _strip_html(
        posting.get("description") or ""
    )
    if desc:
        parts.append(desc)

    for section in posting.get("lists", []):
        header = (section.get("text") or "").strip()
        content = _strip_html(section.get("content") or "")
        if header and content:
            parts.append(f"{header}\n{content}")
        elif content:
            parts.append(content)

    additional = posting.get("additionalPlain") or _strip_html(
        posting.get("additional") or ""
    )
    if additional:
        parts.append(additional)

    return "\n\n".join(parts).strip()


def fetch_lever_jobs(
    companies: list[str],
    keywords: list[str],
    location: str | None = None,
    max_age_days: int | None = None,
) -> list[dict[str, str]]:
    """Fetch and filter jobs from public Lever postings APIs."""
    results: list[dict[str, str]] = []
    with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS, follow_redirects=True) as client:
        for company in companies:
            slug = (company or "").strip()
            if not slug:
                continue
            endpoint = f"https://api.lever.co/v0/postings/{slug}"
            try:
                response = client.get(endpoint, params={"mode": "json"})
                response.raise_for_status()
                postings = response.json()
            except (httpx.HTTPError, ValueError):
                continue

            if not isinstance(postings, list):
                continue

            for posting in postings:
                title = posting.get("text") or ""
                url = posting.get("hostedUrl") or posting.get("applyUrl") or ""
                jd_text = _extract_lever_jd(posting)
                categories = posting.get("categories") or {}
                job_loc = categories.get("location") or ""
                created_at = posting.get("createdAt")

                if not title or not url:
                    continue
                if not _matches_location(job_loc, location):
                    continue
                if not _is_within_max_age(created_at, max_age_days):
                    continue
                if _matches_keywords(title, jd_text, keywords):
                    results.append(
                        _make_job_record(
                            title=title,
                            company=slug,
                            platform="Lever",
                            url=url,
                            jd_text=jd_text,
                        )
                    )
    return results


def fetch_ashby_jobs(
    board_names: list[str],
    keywords: list[str],
    location: str | None = None,
    max_age_days: int | None = None,
) -> list[dict[str, str]]:
    """Fetch and filter jobs from public Ashby job board APIs."""
    results: list[dict[str, str]] = []
    with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS, follow_redirects=True) as client:
        for board in board_names:
            slug = (board or "").strip()
            if not slug:
                continue
            endpoint = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
            try:
                response = client.get(endpoint)
                response.raise_for_status()
                payload = response.json()
            except (httpx.HTTPError, ValueError):
                continue

            for job in payload.get("jobs", []):
                title = job.get("title") or ""
                url = job.get("jobUrl") or job.get("applyUrl") or ""
                jd_text = job.get("descriptionPlain") or _strip_html(
                    job.get("descriptionHtml") or ""
                )
                job_loc = job.get("location") or job.get("locationName") or ""
                if job.get("isRemote") and "remote" not in job_loc.lower():
                    job_loc = f"{job_loc} Remote".strip()
                published_at = job.get("publishedAt")

                if not title or not url:
                    continue
                if not _matches_location(job_loc, location):
                    continue
                if not _is_within_max_age(published_at, max_age_days):
                    continue
                if _matches_keywords(title, jd_text, keywords):
                    results.append(
                        _make_job_record(
                            title=title,
                            company=slug,
                            platform="Ashby",
                            url=url,
                            jd_text=jd_text,
                        )
                    )
    return results


def _parse_workday_board(board_url: str) -> tuple[str, str, str] | None:
    """Extract (origin, tenant, site) from a Workday career board URL."""
    parsed = urlparse((board_url or "").strip())
    if not parsed.scheme or not parsed.netloc:
        return None
    tenant = parsed.netloc.split(".")[0]
    path_parts = [p for p in parsed.path.split("/") if p]
    # Skip locale segments like en-US when present.
    non_locale = [p for p in path_parts if not re.match(r"^[a-z]{2}-[A-Z]{2}$", p)]
    if not non_locale:
        return None
    site = non_locale[0]
    origin = f"{parsed.scheme}://{parsed.netloc}"
    return origin, tenant, site


def fetch_workday_jobs(
    board_urls: list[str],
    keywords: list[str],
    location: str | None = None,
    max_age_days: int | None = None,
) -> list[dict[str, str]]:
    """Fetch and filter jobs from public Workday CXS career endpoints."""
    results: list[dict[str, str]] = []
    with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS, follow_redirects=True) as client:
        for raw_url in board_urls:
            parsed = _parse_workday_board(raw_url)
            if not parsed:
                continue
            origin, tenant, site = parsed
            cxs_url = f"{origin}/wday/cxs/{tenant}/{site}/jobs"

            try:
                response = client.post(
                    cxs_url,
                    json={"appliedFacets": {}, "limit": 20, "offset": 0, "searchText": ""},
                    headers={"Accept": "application/json", "Content-Type": "application/json"},
                )
                response.raise_for_status()
                payload = response.json()
            except (httpx.HTTPError, ValueError):
                continue

            for posting in payload.get("jobPostings", []):
                title = posting.get("title") or ""
                ext_path = posting.get("externalPath") or ""
                if not title or not ext_path:
                    continue

                job_loc = posting.get("locationsText") or ""
                if not _matches_location(job_loc, location):
                    continue

                posted_days = _parse_relative_days(posting.get("postedOn") or "")
                if (
                    max_age_days is not None
                    and max_age_days > 0
                    and posted_days is not None
                    and posted_days > max_age_days
                ):
                    continue

                jd_text = f"{title}\nLocation: {job_loc}\n{posting.get('postedOn') or ''}".strip()
                if _matches_keywords(title, jd_text, keywords):
                    try:
                        detail_resp = client.get(f"{origin}/wday/cxs/{tenant}/{site}{ext_path}")
                        detail_resp.raise_for_status()
                        info = detail_resp.json().get("jobPostingInfo", {})
                        full_desc = _strip_html(info.get("jobDescription") or "")
                        if full_desc:
                            jd_text = full_desc
                    except (httpx.HTTPError, ValueError):
                        pass

                    job_url = f"{origin}/{site}{ext_path}"
                    results.append(
                        _make_job_record(
                            title=title,
                            company=tenant,
                            platform="Workday",
                            url=job_url,
                            jd_text=jd_text,
                        )
                    )
    return results


def fetch_jsearch_jobs(
    query: str,
    location: str = "India",
    num_pages: int = 1,
    max_age_days: int = 7,
) -> list[dict[str, str]]:
    """Fetch jobs from RapidAPI JSearch when JSEARCH_API_KEY is configured."""
    load_dotenv()
    api_key = (os.getenv("JSEARCH_API_KEY") or "").strip()
    if not api_key:
        return []

    if max_age_days <= 1:
        date_posted = "today"
    elif max_age_days <= 3:
        date_posted = "3days"
    elif max_age_days <= 7:
        date_posted = "week"
    elif max_age_days <= 30:
        date_posted = "month"
    else:
        date_posted = "all"

    search_query = f"{query} in {location}".strip() if location else query.strip()
    headers = {
        "X-RapidAPI-Key": api_key,
        "X-RapidAPI-Host": "jsearch.p.rapidapi.com",
    }
    params = {
        "query": search_query,
        "page": "1",
        "num_pages": str(max(1, num_pages)),
        "date_posted": date_posted,
    }

    try:
        with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
            response = client.get(
                "https://jsearch.p.rapidapi.com/search",
                headers=headers,
                params=params,
            )
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError):
        return []

    results: list[dict[str, str]] = []
    for item in payload.get("data", []):
        title = item.get("job_title") or ""
        company = item.get("employer_name") or "Unknown"
        url = item.get("job_apply_link") or item.get("job_google_link") or ""
        jd_text = item.get("job_description") or ""
        if title and url:
            results.append(
                _make_job_record(
                    title=title,
                    company=company,
                    platform="JSearch",
                    url=url,
                    jd_text=jd_text,
                )
            )
    return results


def fetch_linkedin_jobs(
    query: str,
    location: str = "India",
    max_age_days: int = 7,
    max_results: int = 25,
) -> list[dict[str, str]]:
    """Fetch LinkedIn job cards using the persistent Playwright Chrome profile."""
    if not query or not query.strip():
        return []

    seconds = max(1, max_age_days) * 86400
    search_url = (
        f"https://www.linkedin.com/jobs/search/"
        f"?keywords={quote_plus(query.strip())}"
        f"&location={quote_plus((location or 'India').strip())}"
        f"&f_TPR=r{seconds}"
    )

    results: list[dict[str, str]] = []
    try:
        with sync_playwright() as playwright:
            context = _launch_persistent_context(playwright)
            try:
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(2500)

                cards = page.locator(
                    "li.jobs-search-results__list-item, div.base-card, div.job-card-container"
                )
                count = min(cards.count(), max_results)
                for idx in range(count):
                    card = cards.nth(idx)
                    try:
                        link_el = card.locator(
                            "a.job-card-list__title, a.base-card__full-link, a[href*='/jobs/view/']"
                        ).first
                        raw_href = link_el.get_attribute("href") or ""
                        clean_href = _clean_url(raw_href)
                        title = (link_el.inner_text(timeout=1000) or "").strip()

                        company_el = card.locator(
                            ".job-card-container__primary-description, .base-search-card__subtitle, .artdeco-entity-lockup__subtitle"
                        ).first
                        company = (company_el.inner_text(timeout=1000) or "LinkedIn").strip()
                        snippet = (card.inner_text(timeout=1000) or "").strip()

                        if not title or not clean_href:
                            continue
                        results.append(
                            _make_job_record(
                                title=title,
                                company=company,
                                platform="LinkedIn",
                                url=clean_href,
                                jd_text=snippet or f"{title} at {company}",
                            )
                        )
                    except Exception:
                        continue
            finally:
                context.close()
    except Exception:
        return results

    return results


def fetch_naukri_jobs(
    query: str,
    location: str = "India",
    max_age_days: int = 7,
    max_results: int = 25,
) -> list[dict[str, str]]:
    """Fetch Naukri job cards using the persistent Playwright Chrome profile."""
    if not query or not query.strip():
        return []

    slug = re.sub(r"[^a-z0-9]+", "-", query.strip().lower()).strip("-") or "python"
    search_url = (
        f"https://www.naukri.com/{slug}-jobs"
        f"?k={quote_plus(query.strip())}"
        f"&l={quote_plus((location or 'India').strip())}"
        f"&jobAge={max(1, max_age_days)}"
    )

    results: list[dict[str, str]] = []
    try:
        with sync_playwright() as playwright:
            context = _launch_persistent_context(playwright)
            try:
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(2500)

                cards = page.locator("div.srp-jobtuple-wrapper, div.cust-job-tuple, article.jobTuple")
                count = min(cards.count(), max_results)
                for idx in range(count):
                    card = cards.nth(idx)
                    try:
                        link_el = card.locator("a.title").first
                        raw_href = link_el.get_attribute("href") or ""
                        clean_href = _clean_url(raw_href)
                        title = (link_el.inner_text(timeout=1000) or "").strip()

                        comp_el = card.locator("a.comp-name, a.subTitle").first
                        company = (comp_el.inner_text(timeout=1000) or "Naukri").strip()
                        snippet = (card.inner_text(timeout=1000) or "").strip()

                        if not title or not clean_href:
                            continue
                        results.append(
                            _make_job_record(
                                title=title,
                                company=company,
                                platform="Naukri",
                                url=clean_href,
                                jd_text=snippet or f"{title} at {company}",
                            )
                        )
                    except Exception:
                        continue
            finally:
                context.close()
    except Exception:
        return results

    return results


def get_sample_jobs() -> list[dict[str, str]]:
    """Return 3 realistic offline sample job postings for pipeline verification."""
    return [
        _make_job_record(
            title="Python Backend & AI Agent Engineer",
            company="VectorForge AI",
            platform="Sample",
            url="https://careers.vectorforge.example.com/jobs/python-ai-agent-engineer",
            jd_text=(
                "We are looking for a Python Backend & AI Agent Engineer to build "
                "production LLM workflows and agentic systems. Responsibilities include "
                "designing FastAPI microservices backed by PostgreSQL, developing "
                "Retrieval-Augmented Generation (RAG) pipelines with vector databases "
                "(ChromaDB/pgvector), and orchestrating multi-agent tool-calling "
                "workflows using Google ADK / Gemini or open-weight models. Strong "
                "Python, Pydantic, SQL, and Docker skills required."
            ),
        ),
        _make_job_record(
            title="Backend Software Engineer - Python",
            company="CloudScale Systems",
            platform="Sample",
            url="https://jobs.cloudscale.example.com/backend-python-engineer",
            jd_text=(
                "Join our platform engineering team as a Backend Software Engineer. "
                "You will build and maintain scalable REST APIs in Python, optimize "
                "relational SQL queries (PostgreSQL/SQLite), write automated integration "
                "tests, and collaborate with product teams on service reliability and "
                "clean API contracts. Experience with FastAPI, Docker, and Git is a plus."
            ),
        ),
        _make_job_record(
            title="SAP SD Functional Consultant",
            company="Enterprise ERP Solutions",
            platform="Sample",
            url="https://careers.erp-solutions.example.com/sap-sd-functional",
            jd_text=(
                "Seeking an experienced SAP SD Functional Consultant for end-to-end "
                "SAP S/4HANA order-to-cash (OTC) implementation and production support. "
                "Key responsibilities include configuring pricing procedures, condition "
                "techniques, billing documents, output determination, partner functions, "
                "and leading business blueprint workshops with client stakeholders. "
                "No software development required."
            ),
        ),
    ]


def discover_and_store_jobs(
    use_sample: bool = False,
    greenhouse_boards: list[str] | None = None,
    lever_companies: list[str] | None = None,
    ashby_boards: list[str] | None = None,
    workday_urls: list[str] | None = None,
    naukri_query: str | None = None,
    linkedin_query: str | None = None,
    keywords: list[str] | None = None,
    jsearch_query: str | None = None,
    location: str | None = None,
    max_age_days: int = 7,
) -> dict[str, int]:
    """Fetch jobs from configured sources and persist unique postings to SQLite.

    Returns a summary dictionary containing ``fetched``, ``inserted``, and
    ``duplicates`` counts.
    """
    init_db()
    active_keywords = keywords if keywords is not None else DEFAULT_KEYWORDS
    discovered: list[dict[str, str]] = []

    if use_sample:
        discovered.extend(get_sample_jobs())

    if greenhouse_boards:
        discovered.extend(
            fetch_greenhouse_jobs(
                greenhouse_boards,
                active_keywords,
                location=location,
                max_age_days=max_age_days,
            )
        )

    if lever_companies:
        discovered.extend(
            fetch_lever_jobs(
                lever_companies,
                active_keywords,
                location=location,
                max_age_days=max_age_days,
            )
        )

    if ashby_boards:
        discovered.extend(
            fetch_ashby_jobs(
                ashby_boards,
                active_keywords,
                location=location,
                max_age_days=max_age_days,
            )
        )

    if workday_urls:
        discovered.extend(
            fetch_workday_jobs(
                workday_urls,
                active_keywords,
                location=location,
                max_age_days=max_age_days,
            )
        )

    if naukri_query:
        discovered.extend(
            fetch_naukri_jobs(
                query=naukri_query,
                location=location or "India",
                max_age_days=max_age_days,
            )
        )

    if linkedin_query:
        discovered.extend(
            fetch_linkedin_jobs(
                query=linkedin_query,
                location=location or "India",
                max_age_days=max_age_days,
            )
        )

    if jsearch_query:
        discovered.extend(
            fetch_jsearch_jobs(
                query=jsearch_query,
                location=location or "India",
                max_age_days=max_age_days,
            )
        )

    inserted = 0
    duplicates = 0
    for job in discovered:
        outcome = save_discovered_job(
            title=job["title"],
            company=job["company"],
            platform=job["platform"],
            url=job["url"],
            jd_text=job["jd_text"],
        )
        if outcome["status"] == "inserted":
            inserted += 1
        else:
            duplicates += 1

    return {
        "fetched": len(discovered),
        "inserted": inserted,
        "duplicates": duplicates,
    }


if __name__ == "__main__":
    summary = discover_and_store_jobs(use_sample=True)
    print("Discovery summary:", summary)
