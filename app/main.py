"""Desperado coach service: settings and the web app.

Run locally: python -m uvicorn app.main:app --reload --port 8000
"""

import asyncio
import json
import logging
from contextlib import asynccontextmanager, nullcontext
from functools import lru_cache, partial
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.routing import Route

from app.agent import make_llm_client
from app.desperado import DesperadoClient, SIGNATURE_HEADER, TIMESTAMP_HEADER, verify
from app.jobs import JobStore, Worker
from app.mcp_http import MatchLibrary, build_mcp_endpoint, mcp_access
from app.models import WebhookPayload
from app.report import make_llm_report_builder, make_report_builder


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    coach_secret: str                          # shared with Desperado (COACH_SECRET)
    desperado_url: str = "http://localhost:8080"
    database_path: str = "data/coach.db"
    max_skew_seconds: int = 300                # reject signed requests older than 5 minutes

    stockfish_path: str = "stockfish"         # path to the engine binary (STOCKFISH_PATH)
    analysis_depth: int = 10                   # engine search depth per position

    llm_provider: Literal["none", "groq", "ollama"] = "none"
    llm_model: str = ""                        # required when a provider is set
    groq_api_key: SecretStr | None = None      # SecretStr: hidden if settings are ever logged
    ollama_url: str = "http://localhost:11434/v1"
    llm_max_tool_calls: int = Field(8, ge=1)   # only for the evaluation's agent
    llm_timeout_seconds: float = Field(20.0, gt=0)   # for the whole commentary, not per request

    mcp_token_secret: SecretStr | None = None  # signs match tokens; /mcp is off while this is empty
    public_url: str = "http://localhost:8000"  # where clients reach this service

    worker_poll_seconds: float = 1.0
    job_max_attempts: int = 3                  # analysis attempts before giving up
    callback_max_attempts: int = 5             # delivery attempts back to Desperado


@lru_cache
def get_settings() -> Settings:
    return Settings()


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("coach")


def create_app(settings: Settings | None = None, *, start_worker: bool = True) -> FastAPI:
    settings = settings or get_settings()
    mcp = build_mcp_endpoint(settings) if settings.mcp_token_secret else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = JobStore(settings.database_path)
        http = httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0))
        desperado = DesperadoClient(settings.desperado_url, settings.coach_secret, http,
                                    max_attempts=settings.callback_max_attempts)
        llm = make_llm_client(settings, http)
        extra = partial(mcp_access, settings)
        build = (make_llm_report_builder(settings, llm, extra) if llm
                 else make_report_builder(settings.stockfish_path, settings.analysis_depth, extra))
        worker = Worker(store, desperado, build, max_attempts=settings.job_max_attempts,
                        poll_seconds=settings.worker_poll_seconds)
        app.state.store, app.state.worker = store, worker

        task = asyncio.create_task(worker.run_forever()) if start_worker else None
        try:
            # The MCP app's own lifespan never runs inside another app, so its transport is started here.
            async with mcp.running(MatchLibrary(store, settings)) if mcp else nullcontext():
                yield
        finally:
            worker.stop()
            if task:
                await task
            await http.aclose()
            store.close()

    app = FastAPI(title="Desperado coach", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "UP"}

    @app.post("/webhooks/desperado", status_code=202)
    async def receive_webhook(request: Request) -> Response:
        body = await request.body()   # raw bytes: the signature covers exactly these
        if not verify(settings.coach_secret, request.headers.get(TIMESTAMP_HEADER),
                      request.headers.get(SIGNATURE_HEADER), body, settings.max_skew_seconds):
            raise HTTPException(status_code=401, detail="Invalid signature")

        try:
            raw = json.loads(body)
            payload = WebhookPayload.model_validate(raw)
        except (json.JSONDecodeError, ValidationError) as e:
            raise HTTPException(status_code=400, detail=f"Malformed payload: {e}") from e
        if payload.type != "match.finished":
            raise HTTPException(status_code=400, detail=f"Unsupported event type: {payload.type}")

        created = request.app.state.store.enqueue(
            payload.event_id, payload.match.room_code, payload.match.match_id, raw)
        log.info("Webhook %s for room %s: %s", payload.event_id, payload.match.room_code,
                 "queued" if created else "duplicate, ignored")
        # 202 either way: a duplicate delivery means Desperado retried; we already have the job.
        return Response(status_code=202)

    @app.get("/jobs/{event_id}")
    async def job_status(event_id: str, request: Request) -> dict:
        """Debugging aid: where a job is, and its report once done."""
        store: JobStore = request.app.state.store
        job = store.get(event_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job")
        report = store.get_report(event_id)
        if report:
            report.pop("mcp", None)   # this endpoint is public, the token in there isn't
        return {"eventId": job.event_id, "status": job.status.value, "attempts": job.attempts,
                "lastError": job.last_error, "report": report}

    if mcp:
        # A plain route instead of a mount: a mount would redirect /mcp to /mcp/, which not every client follows.
        app.router.routes.append(Route("/mcp", endpoint=mcp))

    return app


app = create_app()
