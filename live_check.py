"""Starts the mock LLM (:9001) and the gateway (:8000), streams a real HTTP
request, and checks tokens arrive spread out over time (not in one lump)."""
import json
import os
import subprocess
import sys
import time

import httpx

env = {**os.environ, "LLM_BASE_URL": "http://127.0.0.1:9001/v1", "LLM_API_KEY": "test"}
procs = [
    subprocess.Popen([sys.executable, "-m", "uvicorn", "mock_llm:mock", "--port", "9001", "--log-level", "warning"], env=env),
    subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000", "--log-level", "warning"], env=env),
]


def wait_ready(url):
    for _ in range(50):
        try:
            httpx.get(url, timeout=0.5)
            return
        except httpx.HTTPError:
            time.sleep(0.2)
    raise RuntimeError(f"{url} never came up")


try:
    wait_ready("http://127.0.0.1:8000/health")
    wait_ready("http://127.0.0.1:9001/docs")

    arrivals, text, event = [], "", None
    t0 = time.perf_counter()
    with httpx.stream("POST", "http://127.0.0.1:8000/chat/stream",
                      json={"messages": [{"role": "user", "content": "hi"}]}, timeout=30) as r:
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event == "token":
                arrivals.append(time.perf_counter() - t0)
                piece = json.loads(line[5:])["text"]
                text += piece
                print(f"{arrivals[-1]:5.2f}s  {piece!r}")

    print("\nFull text:", text)
    print(f"First token: {arrivals[0]:.2f}s | last token: {arrivals[-1]:.2f}s")
    assert len(arrivals) > 5
    assert arrivals[0] < 0.5, "first token should arrive almost immediately"
    assert arrivals[-1] - arrivals[0] > 0.8, "tokens should be spread over time"
    time.sleep(0.3)  # let the BackgroundTask run
    print("Usage log:", httpx.get("http://127.0.0.1:8000/usage").json())
    print("\nLIVE STREAMING TEST PASSED")
finally:
    for p in procs:
        p.terminate()
