import logging
import os
import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from guardrails import ResearchRequest, ResearchResponse
from observability import is_langfuse_enabled
from pipeline import run_research_pipeline

logger = logging.getLogger(__name__)

RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "10"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))

_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_rate_lock = Lock()

app = FastAPI(
    title="ResearchMind API",
    description="Multi-agent research pipeline with input/output guardrails and Langfuse observability.",
    version="1.0.0",
)


def _check_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    with _rate_lock:
        bucket = _rate_buckets[client_ip]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_MAX_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before submitting another research request.",
            )
        bucket.append(now)

@app.get("/")
def check():
    return {
        "FAST API RUNNING..."
    }
@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "langfuse_enabled": is_langfuse_enabled(),
    }


@app.post("/research", response_model=ResearchResponse)
async def create_research_report(payload: ResearchRequest, request: Request) -> ResearchResponse:
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip)

    try:
        result = await run_in_threadpool(run_research_pipeline, payload.topic)
        return ResearchResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Research pipeline failed")
        raise HTTPException(status_code=502, detail=f"Research pipeline failed: {exc}") from exc
