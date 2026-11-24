"""
FastAPI application entry point.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.core.logging_config import setup_logging
from app.core.database import connect_db, close_db
from app.api.papers import router as papers_router

setup_logging()
logger = logging.getLogger(__name__)

# Ensure outputs and data/figures directories exist
_BACKEND_DIR = Path(__file__).resolve().parent
_OUTPUTS_DIR = _BACKEND_DIR.parent / "outputs"
_FRONTEND_DIR = _BACKEND_DIR.parent / "frontend"
_STATIC_DIR = _BACKEND_DIR.parent / "static"
_FIGURES_DIR = _BACKEND_DIR.parent / "data" / "figures"

_OUTPUTS_DIR.mkdir(exist_ok=True)
_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown hooks."""
    await connect_db()
    logger.info("Application startup complete.")
    yield
    await close_db()
    logger.info("Application shutdown complete.")


app = FastAPI(
    title="IEEE Research Paper Generator",
    description=(
        "A multi-agent system (Planner → Literature → Writer → Formatter → Reviewer) "
        "for generating IEEE-style research paper drafts."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS (allow browser direct access) ──────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── API Routes ────────────────────────────────────────────────────────────────
app.include_router(papers_router)


# ── Health endpoints ─────────────────────────────────────────────────────────
@app.get("/api/health", tags=["Health"])
def health_check():
    return {"status": "healthy", "service": "backend"}


@app.get("/health", tags=["Health"])
def health_check_alt():
    return {"status": "healthy", "service": "backend"}


# ── Static figures ────────────────────────────────────────────────────────────
app.mount("/figures", StaticFiles(directory=str(_FIGURES_DIR)), name="figures")

# ── Serve frontend (MUST be last — after all API routes) ─────────────────────
# Mount static assets (css/, js/ directories)
if _FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=str(_FRONTEND_DIR / "css")), name="css")
    app.mount("/js", StaticFiles(directory=str(_FRONTEND_DIR / "js")), name="js")

    @app.get("/", tags=["Frontend"])
    def serve_index():
        return FileResponse(str(_FRONTEND_DIR / "index.html"))

    @app.get("/history", tags=["Frontend"])
    def serve_history():
        return FileResponse(str(_FRONTEND_DIR / "history.html"))

    @app.get("/index.html", tags=["Frontend"])
    def serve_index_html():
        return FileResponse(str(_FRONTEND_DIR / "index.html"))

    @app.get("/history.html", tags=["Frontend"])
    def serve_history_html():
        return FileResponse(str(_FRONTEND_DIR / "history.html"))

    logger.info("Frontend served from: %s", _FRONTEND_DIR)
else:
    @app.get("/", tags=["Health"])
    def home():
        return {
            "message": "IEEE Research Paper Generator API is running!",
            "version": "1.0.0",
            "docs": "/docs",
        }
