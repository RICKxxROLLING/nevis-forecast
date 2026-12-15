"""FastAPI app: JSON endpoints plus a single static page. Built for diagnosis
— does the thing work? — rather than polish (plan §8)."""

from __future__ import annotations

import re
from importlib.resources import files
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response

from nevis_forecast.config import Settings

from . import public as pub
from .api import WebData

# Cloudflare sets this on every request it proxies, tunnel included.
CF_HEADER = "cf-connecting-ip"
_LAN_ONLY = ("/api/docs", "/openapi.json")

_REPORT_NAME = re.compile(r"^[\w.-]+\.(html|md)$")


def create_app(settings: Settings, db, *, status_path: Path | None = None,
               reports_dir: Path | None = None, demo: bool = False) -> FastAPI:
    data = WebData(settings, db, status_path)
    reports = Path(reports_dir or settings.verification.reports_dir)
    index_html = files("nevis_forecast.web").joinpath("static/index.html").read_text(encoding="utf-8")
    onekm_html = files("nevis_forecast.web").joinpath("static/onekm.html").read_text(encoding="utf-8")
    if demo:
        index_html = index_html.replace("<body>", '<body data-demo="1">', 1)

    app = FastAPI(title="Nevis forecast", docs_url="/api/docs", redoc_url=None)
    # The map endpoints (/api/wrf, radar) are a few hundred KB of JSON.
    from fastapi.middleware.gzip import GZipMiddleware

    app.add_middleware(GZipMiddleware, minimum_size=2000)
    mode = settings.web.public

    def is_public(request: Request) -> bool:
        if mode == "always":
            return True
        if mode == "never":
            return False
        return CF_HEADER in request.headers

    @app.middleware("http")
    async def guard(request: Request, call_next):
        public = is_public(request)
        if public and request.url.path.startswith(_LAN_ONLY):
            return PlainTextResponse("Not found", status_code=404)
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["X-Frame-Options"] = "DENY"
        if public:
            resp.headers["X-Robots-Tag"] = "noindex, nofollow"
        return resp

    # One page file, two pages: the forecast, and the Lab (scores and workings).
    forecast_html = index_html.replace("<body", '<body data-page="forecast"', 1)
    lab_html = index_html.replace("<body", '<body data-page="lab"', 1)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return HTMLResponse(forecast_html, headers={"Cache-Control": "no-cache"})

    @app.get("/lab", response_class=HTMLResponse, include_in_schema=False)
    def lab_page():
        return HTMLResponse(lab_html, headers={"Cache-Control": "no-cache"})

    @app.get("/1km", response_class=HTMLResponse, include_in_schema=False)
    def onekm_page():
        return HTMLResponse(onekm_html, headers={"Cache-Control": "no-cache"})

    @app.get("/api/onekm")
    def onekm():
        """1 km verification: our 1 km rain maps scored against the Météo-France radar."""
        return data.onekm()

    @app.get("/api/onekm/hour")
    def onekm_hour(area: str = Query(..., max_length=20), model: str = Query(..., max_length=20),
                   cycle: str = Query(..., max_length=40), i: int = Query(..., ge=0, le=200)):
        """One hour of one run: forecast and radar maps with their scores."""
        return data.onekm_hour(area, model, cycle, i)

    @app.get("/health")
    def health(request: Request):
        """For Uptime Kuma: 200 when every check passes, 503 otherwise."""
        h = data.health()
        body = pub.health(h) if is_public(request) else h
        return JSONResponse(body, status_code=200 if h["ok"] else 503)

    @app.get("/api/summary")
    def summary(request: Request):
        s = data.summary()
        return pub.summary(s) if is_public(request) else s

    @app.get("/api/forecast")
    def forecast(hours: int = Query(96, ge=1, le=384)):
        return data.forecast(hours)

    @app.get("/api/recent")
    def recent(days: int = Query(7, ge=1, le=60), min_lead_h: int = Query(24, ge=0, le=96)):
        return data.recent(days, min_lead_h)

    @app.get("/api/gate")
    def gate():
        """Which models do best here: day-ahead totals by model (our 1 km trial included), AROME against the best global model, and the station contrast."""
        return data.gate()

    @app.get("/api/climate")
    def climate(request: Request):
        """Multi-year context: is this a normal year, a wet one, a drought?"""
        c = data.climate()
        if is_public(request) and c.get("detail"):
            c = {**c, "detail": None}
        return c

    @app.get("/api/convergence")
    def convergence(days: int = Query(3, ge=1, le=4), history_hours: int = Query(72, ge=12, le=168)):
        return data.convergence(days, history_hours)

    @app.get("/api/nowcast")
    def nowcast(request: Request, history_hours: int = Query(24, ge=1, le=168)):
        n = data.nowcast(history_hours)
        return pub.nowcast(n) if is_public(request) else n

    geo_json = files("nevis_forecast.web").joinpath(settings.web.geo_file).read_text(encoding="utf-8")

    @app.get("/api/geo")
    def geo():
        """The site's map for the radar card: coastline (OpenStreetMap), and terrain where it matters."""
        return Response(geo_json, media_type="application/json", headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/stations")
    def stations():
        """Weather station health: still reporting? how many hours usable? which data-quality checks flagged what."""
        return data.stations()

    @app.get("/api/soon")
    def soon():
        """Rain in the next few minutes at the house: the newest check and how the alerts have done."""
        return data.soon()

    @app.get("/api/mos")
    def mos():
        """Phase 2 bias correction: gate progress, or the promoted model's held-out scores and today's correction."""
        return data.mos()

    @app.get("/api/calibration")
    def calibration():
        """Auto-calibration: gate progress, and the fit per window once it is on."""
        return data.calibration()

    @app.get("/api/wrf")
    def wrf(request: Request):
        """Trial: the home-run 1 km WRF model's newest rain map, hourly (empty until a run is stored)."""
        w = data.wrf()
        return pub.wrf(w) if is_public(request) else w

    @app.get("/api/radar")
    def radar(request: Request):
        """Synthetic radar over Nevis: the nowcast's chance of rain per ~1 km square, 3.5 h ahead."""
        r = data.radar()
        return pub.radar(r) if is_public(request) else r

    @app.get("/api/satellite")
    def satellite(request: Request, minutes: int = Query(120, ge=10, le=360)):
        sat = data.satellite(minutes)
        return pub.satellite(sat) if is_public(request) else sat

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
