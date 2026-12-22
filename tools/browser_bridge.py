"""Playwright Human-in-the-Loop (HITL) browser pre-filling bridge."""

import json
from pathlib import Path
import re
from typing import Any

from playwright.sync_api import BrowserContext, Locator, Page, sync_playwright

from tools.profile_tools import DEFAULT_PROFILE_PATH, load_master_profile

DEFAULT_USER_DATA_DIR = "./chrome_job_profile"
REVIEW_PROMPT = (
    "Review the form in the browser and click Submit manually. "
    "Enter [a] to mark APPLIED, [s] to mark SKIPPED, "
    "or [Enter] to leave PREFILLED_PENDING_REVIEW: "
)


def _parse_screening_answers(raw_json: str | None) -> dict[str, str]:
    """Safely parse screening_answers_json into a string dictionary."""
    if not raw_json:
        return {}
    try:
        parsed = json.loads(raw_json)
    except (TypeError, ValueError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): str(v) for k, v in parsed.items() if v is not None}


def _load_candidate_fields(profile_path: str = DEFAULT_PROFILE_PATH) -> dict[str, str]:
    """Extract contact and profile fields from master_profile.md, skipping TODOs."""
    try:
        profile_text = load_master_profile(profile_path=profile_path)
    except FileNotFoundError:
        return {}

    fields: dict[str, str] = {}
    for match in re.finditer(r"^\s*-\s*\*\*(.+?):\*\*\s*(.+?)\s*$", profile_text, re.MULTILINE):
        key = match.group(1).strip().lower()
        value = match.group(2).strip()
        if not value or value.startswith("[TODO"):
            continue
        fields[key] = value

    full_name = fields.get("name", "")
    if full_name:
        parts = full_name.split()
        fields["full_name"] = full_name
        fields["first_name"] = parts[0]
        fields["last_name"] = " ".join(parts[1:]) if len(parts) > 1 else ""
    return fields


def _print_job_summary(
    job: dict[str, Any],
    screening_answers: dict[str, str],
) -> None:
    """Print job details, resume path, and screening answers for quick copy-paste."""
    print("\n" + "=" * 72)
    print(f"Role    : {job.get('title', 'N/A')}")
    print(f"Company : {job.get('company', 'N/A')} ({job.get('platform', 'N/A')})")
    print(f"URL     : {job.get('url', 'N/A')}")
    print(f"Score   : {job.get('match_score', 'N/A')}")
    print(f"Resume  : {job.get('tailored_resume_path') or 'N/A'}")
    if screening_answers:
        print("\nGenerated Screening Answers (copy-paste ready):")
        for key, value in screening_answers.items():
            label = key.replace("_", " ").title()
            print(f"  - {label}: {value}")
    print("=" * 72)


def _launch_persistent_browser(
    playwright: Any,
    user_data_dir: str = DEFAULT_USER_DATA_DIR,
) -> BrowserContext:
    """Launch a persistent Chromium context, preferring installed Chrome with fallback."""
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


def _get_field_descriptor(page: Page, locator: Locator) -> str:
    """Collect label, placeholder, name, id, and aria-label text for a form element."""
    parts: list[str] = []
    for attr in ("aria-label", "placeholder", "name", "id"):
        try:
            val = locator.get_attribute(attr)
            if val:
                parts.append(val)
        except Exception:
            pass

    try:
        el_id = locator.get_attribute("id")
        if el_id:
            label_text = page.locator(f'label[for="{el_id}"]').first.inner_text(timeout=500)
            if label_text:
                parts.append(label_text)
    except Exception:
        pass

    try:
        wrapping_label = locator.locator("xpath=ancestor::label[1]").inner_text(timeout=500)
        if wrapping_label:
            parts.append(wrapping_label)
    except Exception:
        pass

    return " ".join(parts).lower()


def _resolve_field_value(
    descriptor: str,
    is_textarea: bool,
    candidate: dict[str, str],
    screening: dict[str, str],
) -> str:
    """Map a normalized field descriptor to a candidate or screening answer value."""
    if not descriptor:
        return ""

    rules: list[tuple[tuple[str, ...], str]] = [
        (("first name", "first_name", "firstname", "given name"), candidate.get("first_name", "")),
        (("last name", "last_name", "lastname", "family name", "surname"), candidate.get("last_name", "")),
        (("full name", "your name", "candidate name", "name"), candidate.get("full_name", "")),
        (("email", "e-mail"), candidate.get("email", "")),
        (("phone", "mobile", "telephone", "contact number"), candidate.get("phone", "")),
        (("linkedin",), candidate.get("linkedin", "")),
        (("github",), candidate.get("github", "")),
        (("portfolio", "website", "personal site"), candidate.get("portfolio", "")),
        (("notice period", "notice_period", "availability", "how soon"), screening.get("notice_period", "")),
        (("relocat",), screening.get("willing_to_relocate", "")),
        (("work auth", "authorized", "sponsorship", "visa"), screening.get("work_authorization", "")),
        (("expected ctc", "salary", "compensation", "ctc"), screening.get("expected_ctc", "")),
        (
            ("location", "city", "current location", "address"),
            screening.get("current_location") or candidate.get("location", ""),
        ),
        (
            ("experience", "summary", "about", "cover", "why", "tell us"),
            screening.get("relevant_experience_summary", "") if is_textarea else "",
        ),
    ]

    for keywords, value in rules:
        if any(kw in descriptor for kw in keywords):
            cleaned = (value or "").strip()
            if cleaned and not cleaned.startswith("[TODO"):
                return cleaned
    return ""


def _best_effort_prefill(
    page: Page,
    resume_path: str | None,
    candidate: dict[str, str],
    screening: dict[str, str],
) -> None:
    """Attempt non-destructive file upload and input pre-filling without submitting."""
    if resume_path:
        resolved_resume = Path(resume_path)
        if resolved_resume.is_file():
            try:
                file_inputs = page.locator('input[type="file"]')
                count = min(file_inputs.count(), 5)
                for idx in range(count):
                    try:
                        file_inputs.nth(idx).set_input_files(str(resolved_resume.resolve()))
                        break
                    except Exception:
                        continue
            except Exception:
                pass

    selector = (
        'input[type="text"], input[type="email"], input[type="tel"], '
        'input:not([type]), textarea'
    )
    try:
        fields = page.locator(selector)
        count = min(fields.count(), 40)
    except Exception:
        return

    for idx in range(count):
        field = fields.nth(idx)
        try:
            if not field.is_visible():
                continue
            existing = field.input_value(timeout=500)
            if existing and existing.strip():
                continue
            tag_name = field.evaluate("el => el.tagName.toLowerCase()")
            descriptor = _get_field_descriptor(page, field)
            value = _resolve_field_value(
                descriptor=descriptor,
                is_textarea=(tag_name == "textarea"),
                candidate=candidate,
                screening=screening,
            )
            if value:
                field.fill(value, timeout=1000)
        except Exception:
            continue


def prefill_application(job: dict[str, Any]) -> str:
    """Open a job application URL in a persistent browser, pre-fill fields, and await review.

    Never clicks any Submit/Apply/Send button. Returns the user-selected status:
    ``"APPLIED"``, ``"SKIPPED"``, or ``"PREFILLED_PENDING_REVIEW"``.
    """
    screening_answers = _parse_screening_answers(job.get("screening_answers_json"))
    candidate_fields = _load_candidate_fields()
    _print_job_summary(job, screening_answers)

    url = (job.get("url") or "").strip()
    resume_path = job.get("tailored_resume_path")

    with sync_playwright() as playwright:
        context = _launch_persistent_browser(playwright)
        try:
            page = context.pages[0] if context.pages else context.new_page()
            if url:
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=30000)
                except Exception as exc:
                    print(f"[Warning] Could not fully load URL ({exc}). Continuing for manual review.")

            _best_effort_prefill(
                page=page,
                resume_path=resume_path,
                candidate=candidate_fields,
                screening=screening_answers,
            )

            choice = input(REVIEW_PROMPT).strip().lower()
        finally:
            context.close()

    if choice == "a":
        return "APPLIED"
    if choice == "s":
        return "SKIPPED"
    return "PREFILLED_PENDING_REVIEW"
