from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.routers import candidates, feedback, plan, triage

settings = get_settings()
app = FastAPI(title="OrphanWell AI API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(candidates.router)
app.include_router(feedback.router)
app.include_router(plan.router)
app.include_router(triage.router)

if Path(settings.assets_dir).is_dir():
    app.mount("/assets", StaticFiles(directory=settings.assets_dir), name="assets")


@app.get("/health", tags=["meta"])
def health() -> dict[str, str]:
    return {"status": "ok"}
