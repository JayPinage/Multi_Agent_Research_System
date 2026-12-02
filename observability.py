import logging
import os

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


def is_langfuse_enabled() -> bool:
    """Return True when Langfuse credentials are configured."""
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def get_langfuse_callbacks() -> list:
    """Return LangChain CallbackHandler list when Langfuse is configured, else empty list."""
    if not is_langfuse_enabled():
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception as exc:
        logger.warning("Langfuse CallbackHandler unavailable: %s", exc)
        return []


def record_pipeline_scores(
    *,
    topic: str,
    critic_score: int | None,
    grounding_ratio: float,
    total_latency_s: float,
) -> None:
    """Emit summary scores/events to Langfuse when enabled; no-op otherwise."""
    if not is_langfuse_enabled():
        return
    try:
        from langfuse import get_client

        client = get_client()
        with client.start_as_current_observation(
            as_type="span",
            name="research_pipeline_summary",
            input={"topic": topic},
            output={
                "critic_score": critic_score,
                "grounding_ratio": grounding_ratio,
                "total_latency_s": total_latency_s,
            },
        ):
            if critic_score is not None:
                client.score_current_trace(
                    name="critic_score",
                    value=float(critic_score),
                    comment="Critic evaluation score (0-10)",
                )
            client.score_current_trace(
                name="grounding_ratio",
                value=float(grounding_ratio),
                comment="Fraction of cited URLs verified against retrieved sources",
            )
            client.score_current_trace(
                name="total_latency_s",
                value=float(total_latency_s),
                comment="End-to-end pipeline latency in seconds",
            )
        client.flush()
    except Exception as exc:
        logger.warning("Failed to record Langfuse scores: %s", exc)
