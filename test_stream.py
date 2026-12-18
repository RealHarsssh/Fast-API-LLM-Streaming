import json

import httpx
import pytest

from app.main import app, get_client


def openai_sse(tokens):
    body = ""
    for t in tokens:
        body += f"data: {json.dumps({'choices': [{'delta': {'content': t}}]})}\n\n"
    body += f"data: {json.dumps({'choices': []})}\n\n"  # usage-only chunk: must be skipped
    body += "data: [DONE]\n\n"
    return body


def parse_sse(text):
    events = []
    for frame in text.strip().split("\n\n"):
        lines = dict(l.split(": ", 1) for l in frame.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def fake_upstream(status=200, tokens=("Hello", " world", "!")):
    def handler(request: httpx.Request):
        assert request.url.path.endswith("/chat/completions")
        assert json.loads(request.content)["stream"] is True
        if status != 200:
            return httpx.Response(status, text='{"error":"bad key"}')
        return httpx.Response(200, text=openai_sse(tokens), headers={"content-type": "text/event-stream"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.fixture
def api():
    app.state.usage_log.clear()
    yield
    app.dependency_overrides.clear()


async def call(payload, **kw):
    app.dependency_overrides[get_client] = lambda: fake_upstream(**kw)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        return await c.post("/chat/stream", json=payload)


BODY = {"messages": [{"role": "user", "content": "hi"}]}


async def test_tokens_stream_and_done(api):
    r = await call(BODY)
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["token", "token", "token", "done"]
    assert "".join(d["text"] for e, d in events if e == "token") == "Hello world!"
    assert events[-1][1]["tokens"] == 3


async def test_background_task_logged_usage(api):
    await call(BODY)
    assert len(app.state.usage_log) == 1
    assert app.state.usage_log[0]["completed"] is True
    assert app.state.usage_log[0]["chunks"] == 3


async def test_upstream_error_becomes_error_event(api):
    r = await call(BODY, status=401)
    events = parse_sse(r.text)
    assert events[0][0] == "error" and events[0][1]["status"] == 401
    assert app.state.usage_log[0]["completed"] is False


async def test_validation_rejects_empty_messages(api):
    r = await call({"messages": []})
    assert r.status_code == 422


async def test_cors_preflight(api):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        ok = await c.options("/chat/stream", headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type"})
        bad = await c.options("/chat/stream", headers={
            "Origin": "http://evil.example",
            "Access-Control-Request-Method": "POST"})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-origin" not in bad.headers
