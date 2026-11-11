"""FastAPI app: JSON endpoints plus a single static page. Built for diagnosis
— does the thing work? — rather than polish (plan §8)."""

from __future__ import annotations

import re
from importlib.resources import files
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from nevis_forecast.config import Settings

from .api import WebData

_REPORT_NAME = re.compile(r"^[\w.-]+\.(html|md)$")


def create_app(settings: Settings, db, *, status_path: Path | None = None,
               reports_dir: Path | None = None, demo: bool = False) -> FastAPI:
    data = WebData(settings, db, status_path)
    reports = Path(reports_dir or settings.verification.reports_dir)
    index_html = files("nevis_forecast.web").joinpath("static/index.html").read_text(encoding="utf-8")
    if demo:
        index_html = index_html.replace("<body>", '<body data-demo="1">', 1)

    app = FastAPI(title="Nevis forecast", docs_url="/api/docs", redoc_url=None)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return HTMLResponse(index_html, headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    def health():
        """For Uptime Kuma: 200 when every check passes, 503 otherwise."""
        h = data.health()
        return JSONResponse(h, status_code=200 if h["ok"] else 503)

    @app.get("/api/summary")
    def summary():
        return data.summary()

    @app.get("/api/forecast")
    def forecast(hours: int = Query(96, ge=1, le=384)):
        return data.forecast(hours)

    @app.get("/api/recent")
    def recent(days: int = Query(7, ge=1, le=60), min_lead_h: int = Query(24, ge=0, le=96)):
        return data.recent(days, min_lead_h)

    @app.get("/api/nowcast")
    def nowcast(history_hours: int = Query(24, ge=1, le=168)):
        return data.nowcast(history_hours)

    @app.get("/api/satellite")
    def satellite(minutes: int = Query(120, ge=10, le=360)):
        return data.satellite(minutes)

    @app.get("/api/scores")
    def scores():
        return data.scores()

    @app.get("/api/reports")
    def report_list():
        if not reports.is_dir():
            return []
        items = sorted((p for p in reports.iterdir() if _REPORT_NAME.match(p.name)), reverse=True)
        return [{"name": p.name, "url": f"/reports/{p.name}"} for p in items[:52]]

    @app.get("/reports/{name}", include_in_schema=False)
    def report_file(name: str):
        if not _REPORT_NAME.match(name):
            raise HTTPException(404)
        p = reports / name
        if not p.is_file():
            raise HTTPException(404)
        return FileResponse(p, media_type="text/html" if name.endswith(".html") else "text/markdown")

    return app
