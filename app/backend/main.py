"""FastAPI app: `uvicorn app.backend.main:app` (or `python scripts/launch_app.py`)."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import wtexafs

from . import REPO_ROOT, routes_compute, routes_data, routes_export

FRONTEND_DIST = REPO_ROOT / "app" / "frontend" / "dist"

app = FastAPI(title="WT-EXAFS", version=wtexafs.__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)


@app.exception_handler(ValueError)
async def value_error(_: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(KeyError)
async def key_error(_: Request, exc: KeyError):
    detail = exc.args[0] if exc.args else str(exc)
    return JSONResponse(status_code=400, content={"detail": str(detail)})


@app.get("/api/health")
def health():
    return {"status": "ok", "wtexafs_version": wtexafs.__version__,
            "frontend": FRONTEND_DIST.is_dir()}


for r in (routes_data.router, routes_compute.router, routes_export.router):
    app.include_router(r)

if FRONTEND_DIST.is_dir():  # mounted last so /api/* wins
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
