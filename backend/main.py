"""
FastAPI application entry point.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.core.logging_config import setup_logging
from app.core.database import connect_db, close_db
from app.api.papers import router as papers_router
from app.api.auth import router as auth_router

setup_logging()
logger = logging.getLogger(__name__)

# Ensure outputs and data/figures directories exist
_BACKEND_DIR = Path(__file__).resolve().parent
_OUTPUTS_DIR = _BACKEND_DIR.parent / "outputs"
_FRONTEND_DIST_DIR = _BACKEND_DIR.parent / "frontend-react" / "dist"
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
        "A 6-agent system (Planner → Literature → Writer → Diagram → Formatter → Reviewer) "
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
app.include_router(auth_router)
app.include_router(papers_router)


# ── Health endpoints ─────────────────────────────────────────────────────────
@app.get("/api/health", tags=["Health"])
def health_check():
    return {"status": "healthy", "service": "backend"}


@app.get("/health", tags=["Health"])
def health_check_alt():
    return {"status": "healthy", "service": "backend"}


# ── Static figures (strict path guard inside data/figures only) ───────────────
@app.get("/figures/{filename:path}", tags=["Figures"])
def serve_figure(filename: str):
    from app.services.figures import resolve_figure_path
    try:
        target = resolve_figure_path(filename)
    except ValueError:
        raise HTTPException(status_code=404, detail="Not Found")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Not Found")
    return FileResponse(str(target))

# ── Serve React SPA frontend (MUST be last — after all API routes) ───────────
_RESERVED_API_PREFIXES = {"papers", "figures", "api", "health", "docs", "openapi.json", "redoc"}

if _FRONTEND_DIST_DIR.exists():
    _DIST_ASSETS_DIR = _FRONTEND_DIST_DIR / "assets"
    if _DIST_ASSETS_DIR.exists():
        app.mount("/assets", StaticFiles(directory=str(_DIST_ASSETS_DIR)), name="assets")

    @app.get("/", tags=["Frontend"])
    def serve_index():
        return FileResponse(str(_FRONTEND_DIST_DIR / "index.html"))

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str):
        first_segment = full_path.lstrip("/").split("/", 1)[0]
        if first_segment in _RESERVED_API_PREFIXES or first_segment.startswith(".") or ".." in full_path:
            raise HTTPException(status_code=404, detail="Not Found")

        dist_root = _FRONTEND_DIST_DIR.resolve()
        candidate = (_FRONTEND_DIST_DIR / full_path).resolve()
        if candidate.is_relative_to(dist_root) and candidate.is_file():
            return FileResponse(str(candidate))

        return FileResponse(str(_FRONTEND_DIST_DIR / "index.html"))

    logger.info("Frontend served from: %s", _FRONTEND_DIST_DIR)
else:
    @app.get("/", tags=["Health"])
    def home():
        return {
            "message": "IEEE Research Paper Generator API is running! Build frontend-react/ for UI.",
            "version": "1.0.0",
            "docs": "/docs",
        }
