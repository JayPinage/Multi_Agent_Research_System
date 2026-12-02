import logging
import time
from typing import Callable

from dotenv import load_dotenv

from agents import (
    build_scrape_agent,
    build_search_agent,
    critic_chain,
    writer_chain,
)
from guardrails import (
    StepMetrics,
    check_report_grounding,
    parse_critic_score,
    validate_and_sanitize_topic,
)
from observability import get_langfuse_callbacks, record_pipeline_scores

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Conservative context limits to reduce Groq TPM/request pressure.
MAX_SEARCH_CHARS = 4500
MAX_SCRAPED_CHARS = 4500
MAX_RESEARCH_CHARS = 9000
MAX_REPORT_CHARS = 10000


def extract_agent_text(result: dict) -> str:
    for message in reversed(result.get("messages", [])):
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            parts = [
                b.get("text", "")
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            combined = "\n".join(parts).strip()
            if combined:
                return combined
    raise RuntimeError("Agent returned no usable text.")


def invoke_with_tpm_retry(
    chain,
    payload: dict,
    *,
    config: dict | None = None,
    attempts: int = 3,
):
    """Retry transient TPM/rate-limit errors with exponential backoff."""
    for attempt in range(attempts):
        try:
            return chain.invoke(payload, config=config)
        except Exception as exc:
            message = str(exc).lower()
            is_tpm = (
                "tokens per minute" in message
                or "rate_limit_exceeded" in message
                or "error code: 413" in message
            )
            if not is_tpm or attempt == attempts - 1:
                raise
            wait_seconds = 2 ** (attempt + 1)
            logger.warning(
                "Rate limit reached; retrying in %s seconds (attempt %s/%s).",
                wait_seconds,
                attempt + 1,
                attempts,
            )
            time.sleep(wait_seconds)


def run_research_pipeline(
    topic: str,
    on_step: Callable[[str, str], None] | None = None,
) -> dict:
    """Run the 4-stage research pipeline (2 LLM calls total) with guardrails and Langfuse."""
    topic = validate_and_sanitize_topic(topic)
    callbacks = get_langfuse_callbacks()
    run_config = {"callbacks": callbacks} if callbacks else None
    t_total_start = time.perf_counter()

    # Step 1: Deterministic Web Search (0 LLM calls)
    logger.info("Step 1: Search")
    t0 = time.perf_counter()
    search_result = build_search_agent().invoke({"messages": [("user", topic)]})
    search_text = extract_agent_text(search_result)
    search_s = round(time.perf_counter() - t0, 2)
    if on_step:
        on_step("search", search_text)

    # Step 2: Parallel Deterministic Scrape / PDF Read (0 LLM calls)
    logger.info("Step 2: Scrape")
    t0 = time.perf_counter()
    reader_result = build_scrape_agent().invoke(
        {"messages": [("user", search_text[:MAX_SEARCH_CHARS])]}
    )
    scraped = extract_agent_text(reader_result)
    scrape_s = round(time.perf_counter() - t0, 2)
    if on_step:
        on_step("reader", scraped)

    research = (
        f"SEARCH RESULTS:\n{search_text[:MAX_SEARCH_CHARS]}\n\n"
        f"DETAILED SCRAPED CONTENT:\n{scraped[:MAX_SCRAPED_CHARS]}"
    )[:MAX_RESEARCH_CHARS]

    # Step 3: Writer (1 LLM call)
    logger.info("Step 3: Write")
    t0 = time.perf_counter()
    report = invoke_with_tpm_retry(
        writer_chain,
        {"topic": topic, "research": research},
        config=run_config,
    )
    write_s = round(time.perf_counter() - t0, 2)
    if on_step:
        on_step("writer", report)

    # Output grounding guardrail (0 LLM calls)
    grounding = check_report_grounding(report, research)
    if not grounding.grounded:
        logger.warning("Ungrounded URLs detected in report: %s", grounding.ungrounded_urls)

    # Step 4: Critic (1 LLM call)
    logger.info("Step 4: Critic")
    t0 = time.perf_counter()
    feedback = invoke_with_tpm_retry(
        critic_chain,
        {"report": report[:MAX_REPORT_CHARS], "research": research},
        config=run_config,
    )
    critic_s = round(time.perf_counter() - t0, 2)
    if on_step:
        on_step("critic", feedback)

    total_s = round(time.perf_counter() - t_total_start, 2)
    critic_score = parse_critic_score(feedback)

    record_pipeline_scores(
        topic=topic,
        critic_score=critic_score,
        grounding_ratio=grounding.grounding_ratio,
        total_latency_s=total_s,
    )

    metrics = StepMetrics(
        search_s=search_s,
        scrape_s=scrape_s,
        write_s=write_s,
        critic_s=critic_s,
        total_s=total_s,
        llm_calls=2,
    )

    return {
        "topic": topic,
        "report": report,
        "feedback": feedback,
        "critic_score": critic_score,
        "sources": grounding.grounded_urls or grounding.cited_urls,
        "ungrounded_sources": grounding.ungrounded_urls,
        "grounded": grounding.grounded,
        "grounding_ratio": grounding.grounding_ratio,
        "metrics": metrics.model_dump(),
    }


if __name__ == "__main__":
    result = run_research_pipeline(input("Enter a research topic: "))

    print("\n" + "=" * 60 + "\nFINAL REPORT\n" + "=" * 60)
    print(result["report"])

    print("\n" + "=" * 60 + "\nCRITIC FEEDBACK\n" + "=" * 60)
    print(result["feedback"])

    print("\n" + "=" * 60 + "\nMETRICS & GUARDRAILS\n" + "=" * 60)
    print("Score:", result["critic_score"], "/ 10")
    print("Grounded:", result["grounded"], f"({result['grounding_ratio'] * 100:.0f}%)")
    print("Metrics:", result["metrics"])

    print("\n" + "=" * 60 + "\nSOURCES\n" + "=" * 60)
    for url in result["sources"]:
        print("-", url)
