# Talent Market Scout Agent — Write-Up

## 1. Architecture

Built with **LangGraph** (`StateGraph`), one typed `GraphState`, and **Pydantic** outputs (`ClarityCheck`, `SearchPlan`, `BatchAnalysis`, `MarketBrief`).

**Flow:**
`intake → check_clarity → (clarify?) → plan_search → fetch_postings → (broaden_search? max 2×) → analyse → write_brief → END`

**Files:** `state.py` (schemas) · `tools.py` (Adzuna tool + stats) · `graph.py` (agent graph) · `main.py` (FastAPI) · `App.jsx` (UI)

**Key choices:**
- **Python for math, LLM for language:** Salaries and recency are calculated in `tools.py` so numbers are never hallucinated. Gemini handles ambiguity checks, skill merging, and writing the brief.
- **Bounded retries:** If postings are low, `broaden_search` widens titles/window (retry 1) and location/90 days (retry 2), then stops and notes it in Run Notes.

---

## 2. Human-in-the-Loop (HITL)

- **When it pauses:** Vague requests (e.g., *"Engineer, India"*) trigger `clarify_node`, which calls LangGraph's `interrupt()` with 1–3 questions. Clear requests skip the pause.
- **How it resumes:** `MemorySaver` stores the paused state by `thread_id`. `POST /api/resume` continues the same run using `Command(resume=answers)`.
- **No infinite loops:** `asked_once=True` ensures the agent only pauses once per run, even if the user submits a short or blank answer.

---

## 3. Failure Modes

| Issue | What can go wrong | Why kept |
| :--- | :--- | :--- |
| **Skill splits across batches** | Over 200 postings, `MS Excel` and `Excel` may not merge across batches. | Simple exact-key merging keeps the code easy to follow. |
| **Hourly-pay heuristic** | Pay `< 250` (USD/GBP/EUR) is multiplied by `2,080`, which can misread day rates (e.g., `£200/day`). | Adzuna omits pay period; needed one baseline yearly scale. |
| **Truncated descriptions** | Adzuna sends short snippets and code trims to `450` chars per batch item, so late skills can be missed. | Keeps 200-posting batches fast, cheap, and within context limits. |
| **No live FX conversion** | Requesting `USD` for an India role returns `INR` with a caveat. | Keeps every number grounded in real data, never a guessed rate. |
| **In-memory checkpointer** | Server restart clears paused sessions. | `MemorySaver` avoids database setup for a lightweight demo. |

---

## 4. What's Next

- **Fix skill splits across batches:** Run a lightweight final normalization pass (LLM or alias map) to merge variants like `MS Excel` and `Excel` after combining batch counts.
- **Parallel batching:** Use LangGraph's `Send` API for >200 postings.
- **Persistent memory:** Replace `MemorySaver` with SQLite/Postgres and add a `Store` for user preferences.
- **Plan approval pause:** Optional second pause to edit the search plan before calling Adzuna.
- **Reliability & tests:** Add LLM retry/fallback wrappers and eval tests for vague/niche requests.
