# 📄 Multi-Agent IEEE Research Paper Generator

**Major Project-I (AD-706) · July–December 2026**
**Guided by:** Dr. Vasima Khan · Prof. Sonali Zunke
**Team Lead:** Rishu Pandey (0187AS231046)

> An AI-powered pipeline that converts a plain-language project description into a
> fully structured IEEE-format research paper draft — complete with real, verifiable
> citations — in under 60 seconds.

---

## 🎯 What We Built

Most students and researchers spend hours manually structuring papers, hunting for citations, and formatting documents. We built a **five-agent AI pipeline** that automates this entire process.

### Key Capabilities

| Capability | Detail |
|---|---|
| **Auto-structuring** | Maps any project description to all 11 standard IEEE sections |
| **Real citations** | Fetches actual papers from 4 academic APIs — no hallucinated references |
| **Dual export** | Generates both `.docx` (Word) and `.tex` (IEEEtran LaTeX) simultaneously |
| **No-fabrication guarantee** | Writer is instructed to cite only retrieved papers; missing info → placeholder |
| **Multi-LLM support** | Works with Groq (free), Google Gemini (free), or OpenAI |
| **Streaming progress** | Frontend receives live SSE events as each agent completes |
| **History (optional)** | MongoDB stores generated papers; works fully without it |

---

## 🏗️ Architecture

```
User fills Web Form
        │
        ▼
  FastAPI Backend  (/papers/generate)
        │
        ▼
  Orchestrator — pipeline.py
        │
        ├── 🧠  PlannerAgent
        │       • Reads title, problem, methodology, technologies, results
        │       • Generates IEEE section plan with per-section guidance
        │       • Produces 5–8 academic search queries
        │       • Flags missing information (e.g., no results provided)
        │
        ├── 🔍  LiteratureAgent
        │       • Runs search queries concurrently across 4 APIs:
        │         - arXiv         (open access preprints)
        │         - Semantic Scholar (70M+ papers)
        │         - CrossRef       (DOI registry)
        │         - OpenAlex       (open research graph)
        │       • Deduplicates results → returns ≤ 15 unique references (ranked by DOI, year, completeness)
        │
        ├── ✍️   WriterAgent
        │       • Drafts each IEEE section using guidance + references
        │       • Uses [n] citation markers tied to real retrieved papers
        │       • Inserts clearly labelled placeholders if data is missing
        │       • Cites Fig. 1 in Methodology
        │
        ├── 📊  DiagramAgent
        │       • Generates clean system architecture/process diagram JSON
        │       • Enforces ≤10 nodes and ≤14 edges, validated node links
        │       • In demo mode, builds workflow from technologies list
        │       • Renders 300 DPI column-width figure via Graphviz to data/figures/
        │
        ├── 📐  FormatterAgent
        │       • Builds IEEE-compliant .docx (python-docx)
        │       • Builds IEEEtran-compatible .tex (LaTeX template)
        │       • Saves both to outputs/<paper_id>/
        │
        └── ✅  ReviewerAgent
                • Checks citation marker consistency ([n] vs References list)
                • Checks section completeness and word-count thresholds
                • Returns PASS / FAIL with itemised warnings
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Backend** | Python 3.10+, FastAPI | REST API + SSE streaming |
| **LLM** | Groq / Gemini / OpenAI | Section planning & writing |
| **Literature** | arXiv, Semantic Scholar, CrossRef, OpenAlex | Real citation retrieval |
| **Document Export** | `python-docx`, IEEEtran LaTeX template | `.docx` + `.tex` output |
| **Database** | MongoDB via Motor (async) | Paper history — *optional* |
| **Frontend** | React 19 + Vite (`frontend-react/`) | Single-page UI with live SSE progress & History |
| **Async HTTP** | `httpx` | All API calls (non-blocking) |
| **Config** | `pydantic-settings`, `python-dotenv` | Environment management |

---

## 📁 Project Structure

```
major_ieee/
├── .env                              # API keys — NOT committed to git
├── .gitignore
├── requirements.txt                  # All Python dependencies
├── outputs/                          # Generated papers saved here
│   └── <paper_id>/
│       ├── paper.docx
│       └── paper.tex
│
├── backend/
│   ├── main.py                       # FastAPI app entry point + static file serving
│   └── app/
│       ├── core/
│       │   ├── config.py             # Settings via pydantic-settings
│       │   ├── database.py           # MongoDB Motor connection (graceful fallback)
│       │   └── logging_config.py     # Centralised logging setup (UTF-8 safe)
│       │
│       ├── agents/
│       │   ├── base.py               # BaseAgent: shared logging + timing utilities
│       │   ├── llm_client.py         # Multi-backend LLM client (Groq → Gemini → OpenAI)
│       │   ├── planner_agent.py      # 🧠 IEEE section plan + search query generation
│       │   ├── literature_agent.py   # 🔍 Multi-API concurrent literature search
│       │   ├── writer_agent.py       # ✍️  Section-by-section draft generation
│       │   ├── diagram_agent.py      # 📊 System architecture diagram JSON generator
│       │   ├── formatter_agent.py    # 📐 DOCX + LaTeX + PDF export orchestration
│       │   └── reviewer_agent.py     # ✅ Citation, figure & completeness review
│       │
│       ├── diagrams.py               # Graphviz PNG renderer (300 DPI)
│       ├── exporters.py              # IEEE DOCX & LaTeX (.zip + figures/) builders
│       │
│       ├── orchestrator/
│       │   └── pipeline.py           # Runs all 6 agents in sequence; emits SSE events
│       │
│       ├── api/
│       │   └── papers.py             # FastAPI route handlers
│       │
│       ├── schemas/
│       │   └── paper.py              # Pydantic request/response models
│       │
│       └── services/
│           └── history_service.py    # MongoDB CRUD for paper history
│
└── frontend-react/                   # Single React + Vite frontend
    ├── vite.config.js                # Dev server proxy to FastAPI (port 8000)
    └── src/
        ├── App.jsx                   # 6-stage SSE pipeline & /history routing
        ├── services/paperApi.js      # Validation, SSE stream, and history API calls
        └── components/
            ├── ProjectForm.jsx       # Research paper input form
            ├── ProgressStepper.jsx   # 6-agent pipeline stepper
            ├── AgentWorkflow.jsx     # Live status cards for all 6 agents
            ├── PaperPreview.jsx      # Draft preview + Fig. 1 + Remove diagram
            ├── ExportActions.jsx     # DOCX, LaTeX (.zip), PDF download links
            └── HistoryPage.jsx       # Saved papers archive (/history)
```

---

## ⚙️ Setup & Installation

### Prerequisites

- **Python 3.10 or higher**
- **Graphviz System Package** (required for Diagram generation):
  - **Linux (Ubuntu/Debian)**: `sudo apt install graphviz`
  - **macOS**: `brew install graphviz`
  - **Windows**: `winget install Graphviz.Graphviz` or download the Windows installer from [graphviz.org](https://graphviz.org/download/) and ensure its `bin/` folder is on your system `PATH`.
- **At least one free LLM API key** (Groq recommended — fastest and free)
- MongoDB is **optional** (history features are disabled without it, generation still works)

---

### Step 1 — Clone the repository

```powershell
git clone <your-repo-url>
cd major_ieee
```

---

### Step 2 — Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> **Note:** If you get a script execution policy error, run:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

---

### Step 3 — Install dependencies

```powershell
pip install -r requirements.txt
```

---

### Step 4 — Configure your API keys

Open `.env` in the project root and fill in your keys:

```env
# ── PRIMARY LLM: Groq (free, ultra-fast) ────────────────────
# Get your free key at https://console.groq.com → API Keys
GROQ_API_KEY=gsk_your_key_here

# ── Fallback LLM: Google Gemini (free) ──────────────────────
# Get your key at https://aistudio.google.com/app/apikey
GEMINI_API_KEY=AIza_your_key_here

# ── Fallback LLM: OpenAI (paid) ─────────────────────────────
# OPENAI_API_KEY=sk-your_key_here

# ── MongoDB (optional — history features) ───────────────────
MONGO_URI=mongodb://localhost:27017
MONGO_DB_NAME=ieee_paper_generator

# ── Academic APIs (optional — free tiers work without keys) ─
SEMANTIC_SCHOLAR_API_KEY=
CROSSREF_EMAIL=your_email@example.com

# App settings
APP_ENV=development
LOG_LEVEL=INFO
```

**LLM Priority:** The system automatically uses the first key it finds:
`Groq → Gemini → OpenAI`

---

### Step 5 — Run the application

#### Development mode (React hot reload + FastAPI)
Run two terminals:

1. **Terminal 1 — FastAPI backend (port 8000):**
```powershell
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

2. **Terminal 2 — React Vite dev server (port 5173):**
```powershell
cd frontend-react
npm install
npm run dev
```
Open **http://localhost:5173**. Vite proxies `/papers`, `/figures`, `/api`, and `/health` (including SSE streaming and downloads) to `http://127.0.0.1:8000`.

#### Production mode (single FastAPI server)
> **Important:** You **must** run `npm run build` in `frontend-react/` before starting FastAPI in production so `frontend-react/dist` exists for FastAPI to serve at `/` and `/history`.

1. **Build the React frontend (required before serving production):**
```powershell
cd frontend-react
npm install
npm run build
```

2. **Start FastAPI (serves `frontend-react/dist` at `/` and `/history`):**
```powershell
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**.

> If MongoDB is not running, you'll see a warning — this is safe to ignore. All paper generation features work without it.

---

### Step 6 — Generate & Export

Open either **http://localhost:5173** (dev) or **http://localhost:8000** (prod) in your browser.

---

## 🚀 How to Generate a Paper

1. Navigate to **http://localhost:8000**
2. Fill in the form:
   - **Paper Title** — your project title
   - **Problem Statement** — what problem does it solve
   - **Description** — what your system does
   - **Technologies** — e.g., Python, TensorFlow, Flask
   - **Dataset** *(optional)* — e.g., PlantVillage, MNIST
   - **Methodology** — your approach (CNN, transfer learning, etc.)
   - **Results** *(optional)* — accuracy, metrics, benchmarks
3. Click **Generate Paper**
4. Watch the live progress bar as each agent completes
5. Download your paper as **DOCX** or **LaTeX (.tex)**

---

## 🌐 API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the frontend UI |
| `GET` | `/health` | Service health status |
| `POST` | `/papers/generate` | Run the full pipeline (SSE streaming) |
| `POST` | `/papers/validate` | Validate input without generating |
| `GET` | `/papers/history` | List previously generated papers |
| `GET` | `/papers/{id}` | Fetch a single paper record |
| `GET` | `/papers/download/{id}/docx` | Download generated DOCX |
| `GET` | `/papers/download/{id}/latex` | Download generated LaTeX (.zip with figures/) |
| `GET` | `/papers/download/{id}/pdf` | Download generated PDF |
| `DELETE` | `/papers/{id}` | Delete a history record |
| `GET` | `/docs` | Interactive Swagger UI |

---

## 📝 Notes

- **No fabrication:** The Writer Agent is explicitly instructed to cite only papers retrieved by the Literature Agent. If a citation cannot be found, it inserts a clearly marked `[PLACEHOLDER]` instead of inventing one.
- **MongoDB is optional:** If MongoDB is not running locally, history features (`/papers/history`, `/papers/{id}`) are disabled — but paper generation and download work perfectly.
- **Output files** are saved permanently to `outputs/<paper_id>/` as both `paper.docx` and `paper.tex`.
- **Review warnings** are normal — the Reviewer Agent flags missing sections or citation mismatches for you to fix before submission.
- **The output is an AI-assisted draft.** Always review, fact-check, and verify before any academic submission.

---

## 👥 Team

| Name | Roll No. | Role |
|---|---|---|
| **Rishu Pandey** | 0187AS231046 | Team Lead |
| **Deepika Vishwakarma ** | 0187AS231015 | UI&UX |
| **Rahul Kushwaha** | 0187AS231042 | Frontend |
| **Priyanka Vishwakarma** | 0187AS231041 | Research & Development |





**Guided by:** Dr. Vasima Khan · Prof. Sonali Zunke
