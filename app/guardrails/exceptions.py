class GuardrailViolation(Exception):
    """Raised when a guardrail check fails."""

    def __init__(self, guard: str, reason: str):
        self.guard = guard
        self.reason = reason
        super().__init__(f"[{guard}] {reason}")
