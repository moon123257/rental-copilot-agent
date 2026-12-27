from __future__ import annotations

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .db import connect, init_db
from .providers import ProviderError, RuleBasedProvider
from .runtime import AgentRuntime
from .seed import seed_listings
from .tools import ToolError


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    user_id: str = Field(default="demo-user", min_length=1, max_length=80)
    session_id: str | None = Field(default=None, max_length=80)


class ConfirmRequest(BaseModel):
    user_id: str = Field(default="demo-user", min_length=1, max_length=80)


def create_app(settings: Settings | None = None, provider=None, init: bool = True) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if init:
            init_db(settings.db_path)
            with connect(settings.db_path) as conn:
                seed_listings(conn)
        app.state.runtime = AgentRuntime(settings, provider=provider)
        yield

    app = FastAPI(title="Rental Copilot Agent", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        planner = getattr(app.state.runtime.provider, "provider", "openai-compatible" if not isinstance(app.state.runtime.provider, RuleBasedProvider) else "rule-based")
        return {"status": "ok", "planner": planner or "openai-compatible"}

    @app.post("/api/v1/chat")
    def chat(body: ChatRequest):
        try:
            return app.state.runtime.chat(body.message, user_id=body.user_id, session_id=body.session_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None

    @app.post("/api/v1/actions/{action_id}/confirm")
    def confirm(action_id: str, body: ConfirmRequest):
        try:
            return app.state.runtime.tools.confirm_action(action_id, body.user_id)
        except ToolError as exc:
            status = 404 if exc.code == "ACTION_NOT_FOUND" else 403 if exc.code == "FORBIDDEN" else 409
            raise HTTPException(status_code=status, detail={"code": exc.code, "message": exc.message}) from None

    @app.get("/api/v1/traces/{run_id}")
    def trace(run_id: str):
        with connect(settings.db_path) as conn:
            run = conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if run is None:
                raise HTTPException(status_code=404, detail="run 不存在")
            events = conn.execute("SELECT seq, event_type, tool_name, payload, created_at FROM trace_events WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
        data = dict(run)
        return {
            "run": {k: data[k] for k in ("id", "session_id", "user_id", "status", "planner", "model", "step_count", "started_at", "finished_at")},
            "events": [{**dict(e), "payload": json.loads(e["payload"])} for e in events],
        }

    return app


app = create_app()
