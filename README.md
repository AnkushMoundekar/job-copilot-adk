<<<<<<< HEAD
# Multi-Agent Job Search & Application Assistant

A local-first Python and Google ADK multi-agent system that discovers Python Backend and AI/LLM roles, deduplicates postings in SQLite, scores relevance against a single source-of-truth candidate profile, generates tailored Markdown resumes and screening answers, and assists with Human-in-the-Loop (HITL) browser pre-filling via Playwright.

## Architecture

- **`data/master_profile.md`** — Single source of truth for contact links, target roles, technical stack, software/AI projects, enterprise technical experience, and standard screening answers.
- **`tools/db_tools.py`** — SQLite persistence (`data/applications.db`) and SHA-256 deduplication (`DISCOVERED` → `SCORED`/`REJECTED` → `TAILORED` → `PREFILLED_PENDING_REVIEW` / `APPLIED` / `SKIPPED`).
- **`tools/profile_tools.py`** — Loads `data/master_profile.md` and saves tailored Markdown resumes under `data/resumes/`.
- **`tools/job_discovery.py`** — Fetches and normalizes postings from Greenhouse, Lever, Ashby, Workday, Naukri, LinkedIn, optional RapidAPI JSearch, and offline sample postings, with location and max-age filtering.
- **`agents/matcher_agent.py` & `agents/tailor_agent.py`** — Google ADK `LlmAgent`s with strict Pydantic `output_schema` contracts (`MatchResult` and `TailoredApplication`).
- **`agents/pipeline.py`** — Orchestrates evaluation and tailoring for all `DISCOVERED` jobs.
- **`tools/browser_bridge.py`** — Playwright persistent-profile browser pre-filler (`./chrome_job_profile`) that never auto-clicks Submit.
- **`app.py` & `templates/index.html`** — FastAPI + Jinja2 + Tailwind CSS web dashboard wrapping discovery, batch processing, resume/Q&A preview, Playwright HITL pre-fill, and profile editing.
- **`main.py`** — CLI and interactive menu entrypoint.

## Setup

1. **Create and activate the virtual environment, then install dependencies:**
   ```powershell
   uv venv
   uv pip install -r requirements.txt --python .venv\Scripts\python.exe
   .\.venv\Scripts\playwright.exe install chromium
   ```

2. **Configure environment variables in `.env`:**
   - For **Vertex AI ADC**:
     ```env
     GOOGLE_GENAI_USE_VERTEXAI=TRUE
     GOOGLE_CLOUD_PROJECT=your-project-id
     GOOGLE_CLOUD_LOCATION=global
     ```
   - Or for **Google AI Studio**:
     ```env
     GEMINI_API_KEY=your-gemini-api-key
     ```
   - Optional RapidAPI JSearch key:
     ```env
     JSEARCH_API_KEY=your-rapidapi-key
     ```

3. **Review `data/master_profile.md`** and replace any remaining `[TODO: ...]` placeholders with your exact details.

## Daily Workflow

### Web Dashboard (Recommended)

Launch the FastAPI dashboard on `http://127.0.0.1:8000`:

```powershell
.\.venv\Scripts\uvicorn.exe app:app --host 127.0.0.1 --port 8000 --reload
```

### CLI Mode

Run individual stages via CLI flags or launch the interactive menu with `.\.venv\Scripts\python.exe main.py`:

```powershell
# 1. Discover jobs (Greenhouse, Lever, Ashby, Workday, Naukri, LinkedIn, JSearch, or offline sample)
.\.venv\Scripts\python.exe main.py --discover --sample
.\.venv\Scripts\python.exe main.py --discover --boards stripe razorpay --ashby linear --keywords python ai fastapi --location India --max-age-days 7
.\.venv\Scripts\python.exe main.py --discover --naukri "python backend ai" --linkedin "AI Engineer" --location India --max-age-days 7

# 2. Score DISCOVERED jobs and generate tailored resumes (batch size & delay supported)
.\.venv\Scripts\python.exe main.py --process --limit 10 --delay 1.0

# 3. Review & pre-fill TAILORED applications in a persistent browser (manual Submit)
.\.venv\Scripts\python.exe main.py --apply

# 4. Inspect tracked jobs grouped by status
.\.venv\Scripts\python.exe main.py --status

# Optional: clear unprocessed DISCOVERED rows before re-discovering
.\.venv\Scripts\python.exe main.py --clear-discovered
```
=======
# job-copilot-adk
>>>>>>> 40568eb0b434b25d37f242328cd96d2999d24077
