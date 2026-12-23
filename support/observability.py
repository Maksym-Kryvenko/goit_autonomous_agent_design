"""
LangSmith client that masks personal data before upload, shared by both implementations.
"""
import os

from langsmith import Client
from langsmith.anonymizer import create_anonymizer

from support.guardrails import redact_pii

mask_trace = create_anonymizer(lambda text, path: redact_pii(text), max_depth=30)


def tracing_client() -> Client | None:
    """
    None when tracing is off (LANGSMITH_TRACING is not "true").
    """
    if os.environ.get("LANGSMITH_TRACING", "").lower() != "true":
        return None
    return Client(anonymizer=mask_trace)
