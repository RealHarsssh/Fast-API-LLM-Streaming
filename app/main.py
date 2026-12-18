"""Streaming LLM gateway: FastAPI + Server-Sent Events.

POST /chat/stream  -> text/event-stream with events:
    event: token  data: {"text": "Hel"}
    event: done   data: {"tokens": 12, "seconds": 1.23}
    event: error  data: {"status": 401, "detail": "..."}

Works with any OpenAI-compatible Chat Completions API (OpenAI, Together,
Groq, vLLM, Ollama's /v1, ...). Configure with environment variables.
"""

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator, Literal

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

log = logging.getLogger("llm-stream")
logging.basicConfig(level=logging.INFO)

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")]


# ---------- Request models ----------
class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    model: str | None = None
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(512, ge=1, le=4096)


# ---------- Per-request stats, filled during streaming, read by the background task ----------
@dataclass
class StreamStats:
    model: str
    started: float = field(default_factory=time.perf_counter)
    tokens: int = 0
    finished_ok: bool = False
    seconds: float = 0.0


# ---------- App + shared HTTP client ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # One pooled async client for the whole process (reuses TCP/TLS connections).
    app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
    yield
    await app.state.client.aclose()


app = FastAPI(title="LLM Streaming Gateway", lifespan=lifespan)
app.state.usage_log = []  # in-memory demo store; swap for a DB in real life

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,  # never "*" together with credentials
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


def get_client(request: Request) -> httpx.AsyncClient:
    """Dependency, so tests can swap in a fake upstream."""
    return request.app.state.client


# ---------- Helpers ----------
def sse(event: str, data: dict) -> str:
    """Format one SSE frame. The blank line at the end is what terminates the event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def stream_llm(client: httpx.AsyncClient, req: ChatRequest, stats: StreamStats) -> AsyncIterator[str]:
    payload = {
        "model": stats.model,
        "messages": [m.model_dump() for m in req.messages],
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "stream": True,
    }
    headers = {"Authorization": f"Bearer {LLM_API_KEY}"}
    try:
        async with client.stream(
            "POST", f"{LLM_BASE_URL}/chat/completions", json=payload, headers=headers
        ) as resp:
            if resp.status_code != 200:
                detail = (await resp.aread()).decode(errors="replace")[:500]
                yield sse("error", {"status": resp.status_code, "detail": detail})
                return

            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue  # blank keep-alive lines, comments
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                choices = json.loads(data).get("choices") or []
                if not choices:
                    continue  # e.g. a final usage-only chunk
                token = choices[0].get("delta", {}).get("content")
                if token:
                    stats.tokens += 1  # counts streamed chunks, roughly tokens
                    yield sse("token", {"text": token})

        stats.finished_ok = True
        stats.seconds = round(time.perf_counter() - stats.started, 3)
        yield sse("done", {"tokens": stats.tokens, "seconds": stats.seconds})
    except httpx.HTTPError as exc:
        yield sse("error", {"status": 502, "detail": f"Upstream failure: {type(exc).__name__}"})
    finally:
        # Also runs when the browser disconnects mid-stream (generator is cancelled).
        stats.seconds = round(time.perf_counter() - stats.started, 3)


def record_usage(stats: StreamStats, usage_log: list) -> None:
    """Runs AFTER the response has been fully sent, so it adds no latency to the stream."""
    entry = {
        "model": stats.model,
        "chunks": stats.tokens,
        "seconds": stats.seconds,
        "completed": stats.finished_ok,
    }
    usage_log.append(entry)
    log.info("usage %s", entry)


# ---------- Routes ----------
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    client: httpx.AsyncClient = Depends(get_client),
):
    stats = StreamStats(model=req.model or LLM_MODEL)
    background_tasks.add_task(record_usage, stats, request.app.state.usage_log)
    return StreamingResponse(
        stream_llm(client, req, stats),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # stop nginx from buffering the stream
        },
    )


@app.get("/usage")
async def usage(request: Request):
    return request.app.state.usage_log
