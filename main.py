"""Main CLI entrypoint for the multi-agent job search and application assistant."""

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Ensure sibling project packages resolve when this entrypoint is launched
# from outside the project directory.
_PROJECT_ROOT = str(Path(__file__).resolve().parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from agents.pipeline import process_discovered_jobs
from tools.browser_bridge import prefill_application
from tools.db_tools import (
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

STATUS_ORDER = (
    "DISCOVERED",
    "TAILORED",
    "PREFILLED_PENDING_REVIEW",
    "APPLIED",
    "REJECTED",
    "SKIPPED",
    "DISMISSED",
)


def _run_discover(
    use_sample: bool,
    boards: list[str] | None = None,
    lever: list[str] | None = None,
    ashby: list[str] | None = None,
    workday: list[str] | None = None,
    naukri_query: str | None = None,
    linkedin_query: str | None = None,
    keywords: list[str] | None = None,
    jsearch_query: str | None = None,
    location: str | None = None,
    max_age_days: int = 7,
) -> None:
    """Execute job discovery and print the storage summary."""
    if not any(
        [
            use_sample,
            boards,
            lever,
            ashby,
            workday,
            naukri_query,
            linkedin_query,
            jsearch_query,
        ]
    ):
        print(
            "No discovery sources selected. Pass --boards, --lever, --ashby, "
            "--workday, --naukri, --linkedin, --jsearch, or --sample."
        )
        return

    summary = discover_and_store_jobs(
        use_sample=use_sample,
        greenhouse_boards=boards or None,
        lever_companies=lever or None,
        ashby_boards=ashby or None,
        workday_urls=workday or None,
        naukri_query=naukri_query,
        linkedin_query=linkedin_query,
        keywords=keywords or None,
        jsearch_query=jsearch_query,
        location=location,
        max_age_days=max_age_days,
    )
    print("Discovery summary:", summary)


def _parse_index_spec(spec: str, max_idx: int) -> list[int]:
    """Parse comma-separated indices and ranges (e.g. '1,4,7-12') into 1-based ints."""
    selected: set[int] = set()
    for token in spec.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            try:
                start = int(bounds[0].strip())
                end = int(bounds[1].strip())
            except ValueError:
                continue
            lo, hi = min(start, end), max(start, end)
            for idx in range(lo, hi + 1):
                if 1 <= idx <= max_idx:
                    selected.add(idx)
        else:
            try:
                idx = int(part)
            except ValueError:
                continue
            if 1 <= idx <= max_idx:
                selected.add(idx)
    return sorted(selected)


def _print_triage_table(jobs: list[dict]) -> None:
    """Print numbered DISCOVERED jobs for interactive triage."""
    if not jobs:
        print("\nNo DISCOVERED jobs remaining.")
        return

    print(f"\n=== DISCOVERED Jobs Triage Queue ({len(jobs)}) ===")
    print(f"{'[#]':>5} | {'ID':>5} | {'Platform':<10} | {'Company':<20} | {'Title':<38} | Location")
    print("-" * 110)
    for num, job in enumerate(jobs, start=1):
        company = (job.get("company") or "")[:20]
        title = (job.get("title") or "")[:38]
        platform = (job.get("platform") or "")[:10]
        location = (job.get("location") or "Unspecified")[:24]
        print(
            f"{f'[{num}]':>5} | {job['id']:>5} | {platform:<10} | "
            f"{company:<20} | {title:<38} | {location}"
        )


def _print_triage_help() -> None:
    """Print available interactive triage commands."""
    print(
        "\nTriage commands:\n"
        "  drop 1,4,7-12 (or d ...)        Dismiss selected items\n"
        "  keep 2,3,5    (or k ...)        Keep ONLY listed items; dismiss all others\n"
        "  filter-title staff,manager      Dismiss jobs whose title contains any term\n"
        "  filter-loc india,pune,remote    Dismiss jobs NOT matching any location term\n"
        "  view 3        (or v 3)          Print full JD text & URL for item #3\n"
        "  list          (or ls)           Reprint the remaining table\n"
        "  proceed / p / done              Finish triage and optionally run Gemini\n"
    )


def _run_triage(prompt_process: bool = True) -> None:
    """Interactively review and eliminate DISCOVERED jobs before Gemini processing."""
    jobs = list_discovered_jobs()
    if not jobs:
        print("No DISCOVERED jobs to review.")
        return

    _print_triage_table(jobs)
    _print_triage_help()

    while True:
        jobs = list_discovered_jobs()
        if not jobs:
            print("All DISCOVERED jobs have been dismissed.")
            break

        try:
            raw = input("triage> ").strip()
        except EOFError:
            break

        if not raw:
            continue

        lowered = raw.lower()
        if lowered in ("done", "proceed", "p"):
            break
        if lowered in ("help", "?"):
            _print_triage_help()
            continue
        if lowered in ("list", "ls"):
            _print_triage_table(jobs)
            continue

        parts = raw.split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("drop", "d"):
            indices = _parse_index_spec(arg, len(jobs))
            if not indices:
                print("No valid indices specified. Example: drop 1,4,7-12")
                continue
            target_ids = [jobs[i - 1]["id"] for i in indices]
            dismissed = dismiss_jobs(job_ids=target_ids)
            remaining = count_jobs_by_status().get("DISCOVERED", 0)
            print(f"Dismissed {dismissed} job(s). Remaining DISCOVERED: {remaining}")
            _print_triage_table(list_discovered_jobs())
        elif cmd in ("keep", "k"):
            indices = _parse_index_spec(arg, len(jobs))
            if not indices:
                print("No valid indices specified. Example: keep 2,3,5")
                continue
            keep_set = set(indices)
            drop_ids = [job["id"] for idx, job in enumerate(jobs, start=1) if idx not in keep_set]
            dismissed = dismiss_jobs(job_ids=drop_ids)
            remaining = count_jobs_by_status().get("DISCOVERED", 0)
            print(f"Kept {len(keep_set)} job(s), dismissed {dismissed}. Remaining DISCOVERED: {remaining}")
            _print_triage_table(list_discovered_jobs())
        elif cmd == "filter-title":
            terms = [t.strip() for t in arg.split(",") if t.strip()]
            if not terms:
                print("Provide comma-separated title keywords. Example: filter-title staff,principal,manager")
                continue
            dismissed = bulk_dismiss_by_filter(exclude_title_keywords=terms)
            remaining = count_jobs_by_status().get("DISCOVERED", 0)
            print(f"Dismissed {dismissed} job(s) matching title terms. Remaining DISCOVERED: {remaining}")
            _print_triage_table(list_discovered_jobs())
        elif cmd == "filter-loc":
            terms = [t.strip() for t in arg.split(",") if t.strip()]
            if not terms:
                print("Provide comma-separated locations. Example: filter-loc india,bengaluru,pune,remote")
                continue
            dismissed = bulk_dismiss_by_filter(require_location_keywords=terms)
            remaining = count_jobs_by_status().get("DISCOVERED", 0)
            print(f"Dismissed {dismissed} job(s) outside required locations. Remaining DISCOVERED: {remaining}")
            _print_triage_table(list_discovered_jobs())
        elif cmd in ("view", "v"):
            indices = _parse_index_spec(arg, len(jobs))
            if len(indices) != 1:
                print("Specify a single item number. Example: view 3")
                continue
            job = jobs[indices[0] - 1]
            print("\n" + "=" * 72)
            print(f"[{indices[0]}] {job['title']} @ {job['company']} ({job['platform']})")
            print(f"Location: {job.get('location', 'Unspecified')}")
            print(f"URL     : {job['url']}")
            print("-" * 72)
            print(job.get("jd_text") or "(No JD text stored)")
            print("=" * 72 + "\n")
        else:
            print(f"Unknown command '{cmd}'. Type 'help' for available commands.")

    remaining = count_jobs_by_status().get("DISCOVERED", 0)
    if prompt_process and remaining > 0:
        try:
            answer = input(
                f"Run Gemini processing on the remaining {remaining} jobs now? [y/N]: "
            ).strip().lower()
        except EOFError:
            answer = "n"
        if answer in ("y", "yes"):
            _run_process()


def _run_clear_discovered() -> None:
    """Delete all unprocessed DISCOVERED jobs from SQLite."""
    deleted = clear_discovered_jobs()
    print(f"Cleared {deleted} DISCOVERED job(s) from database.")


def _prompt_batch_size(total_discovered: int, default_batch: int = 10) -> int:
    """Prompt the user for a batch size when --limit is omitted."""
    raw = input(
        f"Found {total_discovered} DISCOVERED jobs. "
        f"Enter batch size to process (e.g. 10, 25, 100) [default: {default_batch}]: "
    ).strip()
    if not raw:
        return default_batch
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else default_batch
    except ValueError:
        print(f"Invalid batch size '{raw}'. Using default ({default_batch}).")
        return default_batch


def _run_process(limit: int | None = None, delay: float = 1.0) -> None:
    """Run the ADK matcher and tailor pipeline on a batch of DISCOVERED jobs."""
    total_discovered = count_jobs_by_status().get("DISCOVERED", 0)
    if total_discovered == 0:
        print("No DISCOVERED jobs to process.")
        return

    batch_size = limit if limit is not None else _prompt_batch_size(total_discovered)
    if batch_size <= 0:
        print("Batch size must be positive; skipping processing.")
        return

    summary = asyncio.run(
        process_discovered_jobs(batch_size=batch_size, delay_seconds=delay)
    )
    print("Processing summary:", summary)


def _run_apply() -> None:
    """Open each TAILORED or PREFILLED_PENDING_REVIEW job for HITL browser review."""
    queue = (
        get_jobs_by_status("TAILORED")
        + get_jobs_by_status("PREFILLED_PENDING_REVIEW")
    )
    if not queue:
        print("No TAILORED or PREFILLED_PENDING_REVIEW jobs ready for application.")
        return

    print(f"Found {len(queue)} job(s) ready for review.")
    for job in queue:
        new_status = prefill_application(job)
        update_application_status(job["job_hash"], new_status)
        print(f"Updated status -> {new_status} for {job['title']} @ {job['company']}")


def _run_status() -> None:
    """Print a summary table of all tracked applications grouped by status."""
    init_db()
    print("\n=== Application Pipeline Status ===")
    total = 0
    for status in STATUS_ORDER:
        jobs = get_jobs_by_status(status)
        total += len(jobs)
        print(f"\n[{status}] ({len(jobs)})")
        if not jobs:
            print("  (none)")
            continue
        for job in jobs:
            score = job.get("match_score")
            score_display = f"{score}" if score is not None else "-"
            resume = job.get("tailored_resume_path") or "-"
            print(
                f"  - {job['title']} @ {job['company']} "
                f"| platform={job['platform']} | score={score_display} "
                f"| resume={resume}"
            )
    print(f"\nTotal tracked jobs: {total}")


def _interactive_menu() -> None:
    """Run an interactive CLI menu when no command-line flags are supplied."""
    while True:
        print("\n=== Job Agent Menu ===")
        print("1. Discover jobs (offline sample)")
        print("2. Review & triage DISCOVERED jobs")
        print("3. Process & tailor discovered jobs")
        print("4. Apply via HITL browser pre-fill")
        print("5. View application status")
        print("6. Clear unprocessed DISCOVERED jobs")
        print("7. Exit")
        choice = input("Select an option [1-7]: ").strip()

        if choice == "1":
            _run_discover(use_sample=True)
        elif choice == "2":
            _run_triage()
        elif choice == "3":
            _run_process()
        elif choice == "4":
            _run_apply()
        elif choice == "5":
            _run_status()
        elif choice == "6":
            _run_clear_discovered()
        elif choice == "7":
            print("Exiting.")
            break
        else:
            print("Invalid option. Please enter 1-7.")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Multi-Agent Job Search & HITL Application Assistant",
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help="Discover jobs and store unique postings in SQLite.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Include offline sample jobs during --discover.",
    )
    parser.add_argument(
        "--boards",
        nargs="*",
        default=None,
        help="Greenhouse board tokens to query during --discover.",
    )
    parser.add_argument(
        "--lever",
        nargs="*",
        default=None,
        help="Lever company slugs to query during --discover.",
    )
    parser.add_argument(
        "--ashby",
        nargs="*",
        default=None,
        help="Ashby job board names to query during --discover.",
    )
    parser.add_argument(
        "--workday",
        nargs="*",
        default=None,
        help="Workday career site URLs to query during --discover.",
    )
    parser.add_argument(
        "--naukri",
        type=str,
        default=None,
        help="Naukri search query string during --discover.",
    )
    parser.add_argument(
        "--linkedin",
        type=str,
        default=None,
        help="LinkedIn search query string during --discover.",
    )
    parser.add_argument(
        "--keywords",
        nargs="*",
        default=None,
        help="Keywords for filtering Greenhouse/Lever/Ashby/Workday postings.",
    )
    parser.add_argument(
        "--location",
        type=str,
        default=None,
        help="Location filter (e.g. 'India', 'Remote'; defaults to India for Naukri/LinkedIn/JSearch).",
    )
    parser.add_argument(
        "--max-age-days",
        type=int,
        default=7,
        help="Maximum posting age in days (default: 7).",
    )
    parser.add_argument(
        "--jsearch",
        type=str,
        default=None,
        help="Optional RapidAPI JSearch query string (requires JSEARCH_API_KEY).",
    )
    parser.add_argument(
        "--triage",
        "--review",
        dest="triage",
        action="store_true",
        help="Interactively review and dismiss DISCOVERED jobs before Gemini processing.",
    )
    parser.add_argument(
        "--process",
        action="store_true",
        help="Score DISCOVERED jobs and tailor resumes for matches >= 70.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of DISCOVERED jobs to process in a batch.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay in seconds between processed jobs (default: 1.0).",
    )
    parser.add_argument(
        "--clear-discovered",
        action="store_true",
        help="Delete all unprocessed DISCOVERED jobs from SQLite.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Launch HITL browser pre-filler for TAILORED/pending jobs.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print a status summary table of all tracked jobs.",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""
    init_db()
    parser = build_parser()
    args = parser.parse_args()

    if not any(
        [
            args.discover,
            args.triage,
            args.process,
            args.apply,
            args.status,
            args.clear_discovered,
        ]
    ):
        _interactive_menu()
        return

    if args.clear_discovered:
        _run_clear_discovered()

    if args.discover:
        _run_discover(
            use_sample=args.sample,
            boards=args.boards,
            lever=args.lever,
            ashby=args.ashby,
            workday=args.workday,
            naukri_query=args.naukri,
            linkedin_query=args.linkedin,
            keywords=args.keywords,
            jsearch_query=args.jsearch,
            location=args.location,
            max_age_days=args.max_age_days,
        )
        if (
            not args.triage
            and not args.process
            and count_jobs_by_status().get("DISCOVERED", 0) > 0
        ):
            try:
                ans = input(
                    "Review and eliminate discovered jobs before AI processing? [y/N]: "
                ).strip().lower()
            except EOFError:
                ans = "n"
            if ans in ("y", "yes"):
                _run_triage(prompt_process=True)

    if args.triage:
        _run_triage(prompt_process=not args.process)

    if args.process:
        _run_process(limit=args.limit, delay=args.delay)

    if args.apply:
        _run_apply()

    if args.status:
        _run_status()


if __name__ == "__main__":
    main()
