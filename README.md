# LLM Streaming Gateway (FastAPI + SSE)

## Setup
    pip install -r requirements.txt

## Run against a real provider
    export LLM_API_KEY=sk-...
    export LLM_MODEL=gpt-4o-mini                      # optional
    export LLM_BASE_URL=https://api.openai.com/v1     # optional, any OpenAI-compatible API
    export ALLOWED_ORIGINS=http://localhost:3000      # comma-separated
    uvicorn app.main:app --reload

## Try it
    curl -N -X POST localhost:8000/chat/stream \
      -H 'Content-Type: application/json' \
      -d '{"messages":[{"role":"user","content":"Explain SSE in one sentence"}]}'

(`-N` turns off curl buffering so you see tokens as they arrive.)

## Tests (no API key needed)
    pytest -q            # unit tests with a fake upstream
    python live_check.py  # real uvicorn + mock LLM, proves tokens arrive incrementally
