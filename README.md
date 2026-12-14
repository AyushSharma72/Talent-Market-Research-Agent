# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain**, **Gemini**, and the **Adzuna Jobs API** that turns a hiring request into an evidence-backed talent market brief (JSON + Markdown).

**Live Demo:** https://talent-market-research.vercel.app/

Built as a clean, minimal full-stack app:
- **Backend:** Python, LangGraph `StateGraph`, LangChain (`langchain-google-genai`), FastAPI, Pydantic
- **Frontend:** Minimal Vite + React single-page UI supporting the clarifying pause

---

## Graph Architecture

![Talent Market Scout Graph Architecture](./Images/architecture.png)

---

## Screenshots

### Agent Searching
![Agent Searching Live Postings](./Images/image.png)

### Generated Market Brief Report
![Full Talent Market Brief Report](./Images/report.png)

---

## Setup

### 1. Environment variables
Copy `backend/.env.example` to `backend/.env` (or `.env` at the repo root) and fill in your keys:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash

ADZUNA_APP_ID=your_adzuna_app_id_here
ADZUNA_APP_KEY=your_adzuna_app_key_here

MIN_POSTINGS_TARGET=20
```

### 2. Backend
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate      
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 3. Frontend
In a second terminal:
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests directly to `http://localhost:8000`.

---

## Confidence Tag Thresholds

Every insight carries a confidence tag and the exact number of postings behind it (`n`):

| Tag | Threshold | Meaning |
| :--- | :--- | :--- |
| **High** | ≥ 20 relevant postings (and ≥ 5 with disclosed pay for Compensation insights) | Strong, consistent evidence; safe to share |
| **Medium** | 8–19 relevant postings (or 3–4 with disclosed pay) | Partial or mixed evidence; share with a caveat |
| **Low** | < 8 relevant postings (or < 3 with disclosed pay) | Thin evidence; directional only |

---

## Edge Cases Handled
- **>200 postings:** `analyse_node` splits postings into batches of ≤200 and merges employer & skill counts across batches.
- **Niche roles / small locations:** `broaden_search_node` retries up to **2 times** (wider titles/60-day window, then broader location/90-day window), then continues with what was found and records the caveat in Run Notes.
- **Vague requests / blank clarifying answers:** Triggers `interrupt()` with 1–3 targeted questions; if the user submits a blank answer, logs an assumption and proceeds without looping.
- **Missing or mixed salary data:** Deterministic Python math (`compute_compensation_stats`) converts likely hourly rates to annual (`×2,080`), flags Adzuna-predicted salaries, and handles zero-salary result sets cleanly.
- **Adzuna API timeouts, 429s, and errors:** `fetch_adzuna_jobs` retries transient 429/timeout once and returns structured error warnings appended to Run Notes rather than crashing.

---

## Known Limitations
- **In-memory checkpointer (`MemorySaver`):** Paused threads live in memory and reset if the FastAPI server restarts.
- **Sequential batching:** Large result sets (>200 postings) are analysed sequentially rather than in parallel with LangGraph's `Send` API.
- **Currency & hourly heuristics:** Hourly-to-annual conversion uses a simple threshold heuristic (`< 250` in selected currencies) and does not perform live FX conversion across countries.
- **Single-round clarification:** Only pauses once per run (`asked_once=True`) to avoid annoying users with multi-turn interrogation.
- **Adzuna coverage:** Some locations/seniorities have sparse salary disclosure or fewer postings on Adzuna's free API.

---

## Project Structure
```text
talent-scout-agent/
├── backend/
│   ├── state.py          # Typed GraphState + Pydantic output schemas
│   ├── tools.py          # Adzuna @tool, dedupe, salary/recency stats, Markdown renderer
│   ├── graph.py          # LangGraph StateGraph nodes, conditional edges, MemorySaver
│   ├── main.py           # FastAPI server (/api/health, /api/start, /api/resume)
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/App.jsx       # Single-page UI: form, clarifying pause, brief viewer
│   ├── src/index.css
│   ├── vite.config.js
│   └── package.json
├── samples/              # Clear & ambiguous sample runs (JSON + Markdown)
├── WRITEUP.md            # 1-page architecture & reflection write-up
└── README.md
```
