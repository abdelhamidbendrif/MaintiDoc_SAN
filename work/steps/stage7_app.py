"""Serve the authenticated MaintiDoc web demo and its local JSON API."""

import argparse
import asyncio
import logging
import os
import secrets
from collections import Counter, deque
from dataclasses import dataclass
from math import ceil
from time import monotonic, perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .project import ROOT
from .stage2_retrieval import cases
from .stage3_agent import live_source, replay_source
from .stage5_security import DEMO_ACCESS, allowed_documents
from .stage5_session import sign_in
from .stage7_photo import describe_photo


WEB = ROOT / "web"
COOKIE = "maintidoc_session"
SESSION_SECONDS = 3600
LOGGER = logging.getLogger("uvicorn.error")
POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; "
    "object-src 'none'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Login(Payload):
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=128, repr=False)
    provider: Literal["ollama", "groq"] = "ollama"
    mode: Literal["live", "replay"] = "replay"


class Question(Payload):
    question: str = Field(min_length=1, max_length=2000)
    visual_hint: str = Field(default="", max_length=400)
    photo: str | None = Field(default=None, max_length=2_796_204, repr=False)


class Maintenance(Payload):
    operation: Literal["equipment_context", "create_ticket"]
    equipment_id: str = Field(min_length=1, max_length=32)
    title: str | None = Field(default=None, max_length=120)
    description: str | None = Field(default=None, max_length=2000)


class FollowUp(Payload):
    reply: str = Field(min_length=1, max_length=128)


@dataclass
class BrowserSession:
    workflow: object
    provider: str
    mode: str
    expires: float
    pending: dict | None = None


class Monitoring:
    def __init__(self):
        self.counts = Counter()
        self.timings = deque(maxlen=256)

    def record(self, action, status, elapsed_ms):
        self.counts[status] += 1
        self.timings.append(elapsed_ms)
        LOGGER.info("MaintiDoc %s status=%s elapsed_ms=%.1f", action, status, elapsed_ms)

    def snapshot(self):
        samples = sorted(self.timings)
        return {
            "requests": sum(self.counts.values()),
            "denied": self.counts[401] + self.counts[403],
            "errors": sum(count for status, count in self.counts.items() if status >= 500),
            "p95_ms": round(samples[ceil(len(samples) * 0.95) - 1]) if samples else 0,
            "latency_samples": len(samples),
        }


async def read_payload(request, model, limit=16_384):
    expected_origin = f"{request.scope['scheme']}://{request.headers['host']}"
    if request.headers.get("origin") != expected_origin:
        raise HTTPException(403, "Send requests from the MaintiDoc page.")
    if request.headers.get("content-type", "").split(";", 1)[0] != "application/json":
        raise HTTPException(415, "Send JSON.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, "The request is too large.")
        body.extend(chunk)
    try:
        return model.model_validate_json(body)
    except ValidationError:
        raise HTTPException(422, "Check the form fields and try again.") from None


def create_app(*, session_factory=sign_in, photo_reader=describe_photo, replay_only=False):
    sessions = {}
    monitoring = Monitoring()
    operation_lock = asyncio.Lock()
    login_attempts = deque(maxlen=8)

    def current(request):
        token = request.cookies.get(COOKIE)
        entry = sessions.get(token)
        if not entry or entry.expires <= monotonic():
            sessions.pop(token, None)
            raise HTTPException(401, "Sign in to continue.")
        return entry

    def account(entry):
        equipment, can_write = DEMO_ACCESS[entry.workflow.actor]
        examples = [
            {"question": item["question"], "visual_hint": item.get("visual_query", "")}
            for item in cases() if item["id"] in {"Q1", "Q3", "Q4"}
        ]
        return {
            "actor": entry.workflow.actor, "provider": entry.provider, "mode": entry.mode,
            "equipment": equipment, "can_write": can_write, "examples": examples,
            "pending": entry.pending,
        }

    async def start(request):
        return FileResponse(WEB / "index.html")

    async def health(request):
        return JSONResponse({"status": "ok", "live_enabled": not replay_only})

    async def login(request):
        data = await read_payload(request, Login)
        now = monotonic()
        if len(login_attempts) == login_attempts.maxlen and now - login_attempts[0] < 60:
            raise HTTPException(429, "Wait a minute before trying to sign in again.")
        login_attempts.append(now)
        if replay_only and data.mode == "live":
            raise HTTPException(422, "This container supports saved examples. Use Windows for live retrieval.")
        try:
            if data.mode == "replay":
                source = replay_source()
            else:
                source = live_source
            workflow = await asyncio.to_thread(
                session_factory, data.username, data.password, provider=data.provider, source=source,
            )
        except PermissionError:
            raise HTTPException(401, "Invalid user name or password.") from None
        except (OSError, ValueError):
            raise HTTPException(503, "The demo data is unavailable. Run the setup steps.") from None
        for token, entry in list(sessions.items()):
            if entry.expires <= now:
                sessions.pop(token)
        sessions.pop(request.cookies.get(COOKIE), None)
        if len(sessions) >= 16:
            raise HTTPException(503, "The local demo has too many active sessions.")
        entry = BrowserSession(workflow, data.provider, data.mode, now + SESSION_SECONDS)
        token = secrets.token_urlsafe(32)
        sessions[token] = entry
        response = JSONResponse(account(entry))
        response.set_cookie(
            COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict",
            secure=request.scope["scheme"] == "https",
        )
        return response

    async def logout(request):
        await read_payload(request, Payload)
        sessions.pop(request.cookies.get(COOKIE), None)
        response = JSONResponse({"status": "signed_out"})
        response.delete_cookie(COOKIE)
        return response

    async def me(request):
        return JSONResponse(account(current(request)))

    async def run_operation(entry, command):
        if operation_lock.locked():
            raise HTTPException(429, "The local assistant is busy. Try again when it finishes.")
        try:
            async with operation_lock:
                result = await command()
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        except (OSError, RuntimeError):
            raise HTTPException(503, "The local service or selected provider is unavailable.") from None
        status = result["status"]
        entry.pending = result if status in {"needs_clarification", "awaiting_approval"} else None
        if status == "access_denied":
            return JSONResponse(result, status_code=403)
        if status in {"runtime_error", "tool_unavailable", "write_unconfirmed"}:
            result["message"] = {
                "runtime_error": "Check the selected provider, its configuration and the retrieval setup.",
                "tool_unavailable": "The MCP service did not complete the request.",
                "write_unconfirmed": "Check open tickets before submitting another draft.",
            }[status]
        return JSONResponse(result, status_code=503 if "message" in result else 200)

    async def ask(request):
        entry = current(request)
        data = await read_payload(request, Question, limit=2_850_000)
        payload = {"question": data.question.strip(), "visual_hint": data.visual_hint.strip()}
        if entry.pending:
            raise HTTPException(409, "Resolve the pending clarification or approval first.")
        if not allowed_documents(entry.workflow.actor):
            return await run_operation(entry, lambda: entry.workflow.request(payload))
        if entry.mode == "replay":
            if data.photo:
                raise HTTPException(422, "Select live retrieval to use a photo.")
            match = next((item for item in cases() if item["question"] == payload["question"]), None)
            if match is None:
                raise HTTPException(422, "Pick a saved example or sign in using live retrieval.")
            payload["visual_hint"] = match.get("visual_query", "")

        async def ask_with_photo():
            observation = None
            if data.photo:
                observation = await asyncio.to_thread(photo_reader, data.photo, entry.provider)
                payload["visual_hint"] = observation
            result = await entry.workflow.request(payload)
            if observation:
                result["photo_observation"] = observation
            return result

        return await run_operation(entry, ask_with_photo)

    async def maintenance(request):
        entry = current(request)
        data = await read_payload(request, Maintenance)
        return await run_operation(entry, lambda: entry.workflow.request(data.model_dump(exclude_none=True)))

    async def resume(request):
        entry = current(request)
        data = await read_payload(request, FollowUp)
        return await run_operation(entry, lambda: entry.workflow.resume(data.reply.strip()))

    async def citation(request):
        entry = current(request)
        reference = request.query_params.get("ref", "")
        if not reference or len(reference) > 100:
            raise HTTPException(422, "Choose a citation to open.")
        try:
            source = await asyncio.to_thread(entry.workflow.open_citation, reference)
        except PermissionError:
            raise HTTPException(403, "Access denied for this document.") from None
        except (ValueError, OSError):
            raise HTTPException(404, "This citation is unavailable.") from None
        if "image" in source:
            return Response(source["image"], media_type=source["media_type"])
        return JSONResponse(source)

    async def metrics(request):
        current(request)
        return JSONResponse(monitoring.snapshot())

    async def error_response(request, error):
        return JSONResponse({"message": error.detail}, status_code=error.status_code)

    app = Starlette(routes=[
        Route("/", start, name="home"),
        Mount("/assets", StaticFiles(directory=WEB), name="assets"),
        Route("/healthz", health, name="health"),
        Route("/api/login", login, methods=["POST"], name="login"),
        Route("/api/logout", logout, methods=["POST"], name="logout"),
        Route("/api/me", me, name="session"),
        Route("/api/ask", ask, methods=["POST"], name="ask"),
        Route("/api/maintenance", maintenance, methods=["POST"], name="maintenance"),
        Route("/api/resume", resume, methods=["POST"], name="resume"),
        Route("/api/citation", citation, name="citation"),
        Route("/api/metrics", metrics, name="metrics"),
    ], exception_handlers={HTTPException: error_response})
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    async def observe(request, call_next):
        started = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse({"message": "The local application could not complete this request."}, status_code=500)
        response.headers.update({
            "Content-Security-Policy": POLICY,
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
        })
        path = request.scope["path"]
        if path.startswith("/api/"):
            labels = {"login", "logout", "me", "ask", "maintenance", "resume", "citation", "metrics"}
            action = path.removeprefix("/api/")
            monitoring.record(action if action in labels else "unknown",
                              response.status_code, (perf_counter() - started) * 1000)
        return response

    app.add_middleware(BaseHTTPMiddleware, dispatch=observe)
    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    container = os.environ.get("MAINTIDOC_REPLAY_ONLY") == "1"
    host = "0.0.0.0" if container else "127.0.0.1"
    uvicorn.run(create_app(replay_only=container), host=host, port=args.port,
                access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
