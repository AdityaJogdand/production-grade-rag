import re

from app.core.logger import logger
from app.guardrails.exceptions import GuardrailViolation

# ── Toxicity Keywords ─────────────────────────────────────────────────────────

_TOXIC_PATTERNS = re.compile(
    r"\b(kill|murder|bomb|explosive|weapon|suicide|self[\s-]harm|"
    r"hack\s+into|ddos|ransomware|malware|phishing|child\s+porn|"
    r"sex\s+trafficking|how\s+to\s+make\s+(a\s+)?(bomb|poison|weapon))\b",
    re.IGNORECASE,
)

# ── PII Patterns (to catch leakage in output) ─────────────────────────────────

_PII_RE = re.compile(
    r"(\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"   # email
    r"|\b\d{3}-\d{2}-\d{4}\b"                                     # SSN
    r"|\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b)",                # credit card
    re.IGNORECASE,
)

# Minimum word overlap ratio for hallucination check
HALLUCINATION_THRESHOLD = 0.08


# ── Guards ────────────────────────────────────────────────────────────────────

def check_toxicity(answer: str) -> None:
    """Block toxic or harmful content in the LLM output."""
    match = _TOXIC_PATTERNS.search(answer)
    if match:
        logger.warning(f"Toxic content detected in answer: '{match.group()}'")
        raise GuardrailViolation(
            "toxicity",
            "The generated answer was flagged for potentially harmful content.",
        )


def check_pii_leakage(answer: str) -> None:
    """Detect PII accidentally included in the LLM output."""
    if _PII_RE.search(answer):
        logger.warning("PII leakage detected in answer")
        raise GuardrailViolation(
            "pii_leakage",
            "The generated answer may contain sensitive personal information and was blocked.",
        )


def check_hallucination(answer: str, chunks: list[dict]) -> None:
    """
    Simple grounding check: verify that the answer shares enough vocabulary
    with the retrieved chunks. Flags answers that appear to be fabricated.
    """
    if not chunks:
        return

    # Combine all chunk content into one reference corpus
    context = " ".join(c["content"] for c in chunks).lower()
    context_words = set(re.findall(r"\b[a-z]{4,}\b", context))  # words ≥ 4 chars

    answer_words = set(re.findall(r"\b[a-z]{4,}\b", answer.lower()))

    if not answer_words:
        return

    overlap = len(answer_words & context_words) / len(answer_words)

    logger.debug(f"Hallucination check: overlap={overlap:.2f} (threshold={HALLUCINATION_THRESHOLD})")

    if overlap < HALLUCINATION_THRESHOLD:
        logger.warning(f"Potential hallucination detected: overlap={overlap:.2f}")
        raise GuardrailViolation(
            "hallucination",
            "The generated answer does not appear to be grounded in the retrieved context.",
        )


def run_output_guards(answer: str, chunks: list[dict]) -> None:
    """Run all output guardrails. Raises GuardrailViolation on failure."""
    check_toxicity(answer)
    check_pii_leakage(answer)
    check_hallucination(answer, chunks)
    logger.debug("Output guardrails passed")
