class IntentProcessingError(Exception):
    """Base exception for all intent processing errors."""

    pass


class ClarificationLimitError(IntentProcessingError):
    """Raised when clarification rounds exceed CLARIFICATION_LIMIT."""

    def __init__(self, limit: int):
        super().__init__(
            f"Clarification limit of {limit} rounds reached. Please rephrase your intent and start again."
        )
        self.limit = limit


class ClarificationNeededError(IntentProcessingError):
    """Raised when a pipeline stage needs user input before proceeding."""

    def __init__(self, question: str):
        super().__init__(question)
        self.question = question


class RevisionLimitError(IntentProcessingError):
    """Raised when IRM revision rounds exceed REVISION_LIMIT."""

    def __init__(self, limit: int):
        super().__init__(
            f"Revision limit of {limit} rounds reached. The generated IRM will be used as-is or you can start over."
        )
        self.limit = limit


class UnmappableTaskError(IntentProcessingError):
    """Raised when one or more tasks cannot be mapped to a whitelisted tool."""

    def __init__(self, unmappable: list[dict]):
        descriptions = ", ".join(t.get("task_id", "unknown") for t in unmappable)
        super().__init__(
            f"Could not map the following tasks to available tools: {descriptions}"
        )
        self.unmappable_tasks = unmappable


class LLMParseError(IntentProcessingError):
    """Raised when LLM output cannot be parsed as valid JSON."""

    def __init__(self, message: str, raw_output: str = ""):
        super().__init__(message)
        self.raw_output = raw_output


class LLMSchemaError(IntentProcessingError):
    """Raised when parsed LLM JSON does not match the expected schema."""

    def __init__(self, message: str, errors: list | None = None):
        super().__init__(message)
        self.errors = errors or []


class LLMAPIError(IntentProcessingError):
    """Raised when an LLM API returns a non-200 response."""

    def __init__(self, status_code: int, body: str):
        super().__init__(f"LLM API error {status_code}: {body[:200]}")
        self.status_code = status_code


class LLMJSONError(IntentProcessingError):
    """Raised when an LLM fails to return valid JSON after all retries."""

    def __init__(self, last_raw: str):
        super().__init__("LLM failed to return valid JSON after all retries.")
        self.last_raw = last_raw


class SecurityError(IntentProcessingError):
    """Raised when a disallowed path or injection attempt is found in LLM output."""

    pass


class SandboxViolationError(SecurityError):
    """Raised when a tool targets a path outside SANDBOX_ROOT."""

    pass
