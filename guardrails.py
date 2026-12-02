import re
from dataclasses import dataclass
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

MAX_TOPIC_LENGTH = 500
MIN_REPORT_LENGTH = 100

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|show|print|leak)\s+(your\s+)?(system\s+prompt|api\s*key|env|secrets?)", re.IGNORECASE),
    re.compile(r"<\s*script\b", re.IGNORECASE),
    re.compile(r"\b(jailbreak|bypass\s+guardrails?)\b", re.IGNORECASE),
]


def validate_and_sanitize_topic(topic: str) -> str:
    """Validate and sanitize a research topic against abuse and prompt injection."""
    if not isinstance(topic, str):
        raise ValueError("Topic must be a string.")

    # Strip control characters and collapse excessive whitespace.
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", topic).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    if not cleaned:
        raise ValueError("Research topic cannot be empty.")
    if len(cleaned) > MAX_TOPIC_LENGTH:
        raise ValueError(f"Topic cannot exceed {MAX_TOPIC_LENGTH} characters.")
    if not any(char.isalnum() for char in cleaned):
        raise ValueError("Enter a valid research topic.")

    # Reject inputs that are only a URL rather than a research topic.
    if re.fullmatch(r"https?://\S+", cleaned, re.IGNORECASE):
        raise ValueError("Please enter a research topic, not just a URL.")

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            raise ValueError("Topic contains disallowed instruction-like patterns.")

    return cleaned


def extract_urls(text: str) -> list[str]:
    """Extract unique valid HTTP(S) URLs from text."""
    candidates = re.findall(r"https?://[^\s<>\]\[\"']+", text or "")
    valid: list[str] = []
    for candidate in candidates:
        url = candidate.rstrip(".,);}:!?")
        parsed = urlparse(url)
        if parsed.scheme in {"http", "https"} and parsed.hostname:
            if url not in valid:
                valid.append(url)
    return valid


def _normalize_url(url: str) -> str:
    return url.strip().rstrip("/")


@dataclass
class GroundingResult:
    cited_urls: list[str]
    grounded_urls: list[str]
    ungrounded_urls: list[str]
    grounded: bool
    grounding_ratio: float


def check_report_grounding(report: str, evidence_text: str) -> GroundingResult:
    """Verify that URLs cited in the report exist in the collected research evidence."""
    if not report or len(report.strip()) < MIN_REPORT_LENGTH:
        raise RuntimeError("Generated report failed minimum length guardrail.")

    cited = extract_urls(report)
    allowed_set = {_normalize_url(u) for u in extract_urls(evidence_text)}

    grounded_urls = [u for u in cited if _normalize_url(u) in allowed_set]
    ungrounded_urls = [u for u in cited if _normalize_url(u) not in allowed_set]

    ratio = (len(grounded_urls) / len(cited)) if cited else 1.0
    return GroundingResult(
        cited_urls=cited,
        grounded_urls=grounded_urls,
        ungrounded_urls=ungrounded_urls,
        grounded=(len(ungrounded_urls) == 0),
        grounding_ratio=round(ratio, 3),
    )


def parse_critic_score(feedback: str) -> int | None:
    """Extract numeric X/10 score from critic feedback without an extra LLM call."""
    match = re.search(r"Score:\s*(\d{1,2})\s*/\s*10", feedback or "", re.IGNORECASE)
    if not match:
        return None
    score = int(match.group(1))
    return score if 0 <= score <= 10 else None


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=MAX_TOPIC_LENGTH, description="Research topic")

    @field_validator("topic")
    @classmethod
    def _validate_topic(cls, value: str) -> str:
        return validate_and_sanitize_topic(value)


class StepMetrics(BaseModel):
    search_s: float = 0.0
    scrape_s: float = 0.0
    write_s: float = 0.0
    critic_s: float = 0.0
    total_s: float = 0.0
    llm_calls: int = 2


class ResearchResponse(BaseModel):
    topic: str
    report: str
    feedback: str
    critic_score: int | None = None
    sources: list[str]
    ungrounded_sources: list[str] = Field(default_factory=list)
    grounded: bool = True
    grounding_ratio: float = 1.0
    metrics: StepMetrics
