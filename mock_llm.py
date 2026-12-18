"""Fake OpenAI-compatible upstream that streams one word every 150 ms.
Lets you test the gateway with no API key and no cost."""
import asyncio
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

mock = FastAPI()
WORDS = "Streaming lets users read the answer while the model is still writing it.".split()


@mock.post("/v1/chat/completions")
async def completions(body: dict):
    async def gen():
        for i, w in enumerate(WORDS):
            chunk = {"choices": [{"delta": {"content": ("" if i == 0 else " ") + w}}]}
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0.15)
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
