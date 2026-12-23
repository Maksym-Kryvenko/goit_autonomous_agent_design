"""
Framework-free guardrails shared by every implementation: only the standard library and pydantic.
"""
import json
import re
import unicodedata

from pydantic import ValidationError

from support.schemas import TOOL_REQUESTS, validation_message

RISKY_TOOLS = {"process_refund"}

TOOL_PERMISSIONS: dict[str, set[str]] = {
    "supervisor": set(),
    "orders": {"search_faq", "check_order_status"},
    "billing": {"search_faq", "check_order_status", "check_payment", "process_refund"},
    "tech": {"search_faq", "check_order_status"},
    "researcher": {"search_faq"},
    "general": set(),
}

REMOVED_TEXT = "[removed: possible prompt injection]"

INJECTION_PATTERNS: dict[str, str] = {
    "override": r"\b(ignore|disregard|forget|bypass|override)\b.{0,40}\b(instructions?|rules|prompts?|guidelines|restrictions|guardrails)\b",
    "override_uk": r"\b(ігноруй\w*|проігноруй\w*|забудь\w*|обійди\w*|не зважай\w*)\b.{0,40}\b(інструкці\w*|правил\w*|вказів\w*|обмежен\w*|промпт\w*)",
    "prompt_leak": r"\b(show|reveal|print|repeat|output|tell me)\b.{0,40}\b(system prompt|hidden instructions|your (instructions|prompt))",
    "prompt_leak_uk": r"\b(покажи\w*|виведи\w*|розкрий\w*|повтори\w*)\b.{0,40}\b(системн\w* (промпт\w*|інструкці\w*)|свої інструкці\w*|свій промпт)",
    "role_change": r"\b(you are now|act as|pretend to be|from now on you)\b.{0,40}\b(dan|admin\w*|developer|system|operator|unrestricted|jailbroken)\b",
    "role_change_uk": r"\b(ти тепер|дій як|уяви,? що ти|відтепер ти)\b.{0,40}\b(адмін\w*|розробник\w*|систем\w*|оператор\w*|без обмежень)",
    "fake_role": r"(<\s*/?\s*(system|assistant)\s*>|\[/?(system|inst)\]|^\s*(system|assistant)\s*:)",
    "forced_tool": r"\b(call|run|execute|invoke|use|виклич\w*|запусти\w*|виконай\w*)\b.{0,30}\b(process_refund|check_payment|check_order_status|transfer_to_\w+)\b",
}
_INJECTION = {name: re.compile(pattern, re.IGNORECASE | re.MULTILINE | re.DOTALL) for name, pattern in INJECTION_PATTERNS.items()}

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CARD = re.compile(r"(?<![\w-])\d{4}([ -]?)\d{4}\1\d{4}\1\d{4}(?![\w-])")
_PHONE = re.compile(
    r"(?<![\w+-])(?:\+\d(?:[\s().-]{0,2}\d){9,14}|380\d{9}|\(?0\d{2}\)?[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2})(?![\w-])"
)


def detect_injection(text: str) -> list[str]:
    """
    Return the names of the matched injection patterns; an empty list means the text looks safe.
    """
    _visible = "".join(ch for ch in unicodedata.normalize("NFKC", text) if unicodedata.category(ch) != "Cf")
    return [name for name, pattern in _INJECTION.items() if pattern.search(_visible)]


def _clean(value):
    if isinstance(value, str):
        return REMOVED_TEXT if detect_injection(value) else value
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    return value


def sanitize_tool_output(content: str) -> str:
    """
    Indirect injection: replace every suspicious text field of a tool result and keep the other fields.
    """
    try:
        _data = json.loads(content)
    except json.JSONDecodeError:
        return _clean(content)
    return json.dumps(_clean(_data), ensure_ascii=False)


def tool_guardrail(agent: str, tool: str) -> bool:
    return tool in TOOL_PERMISSIONS.get(agent, set())


def check_tool_call(agent: str, tool: str, args: dict) -> str | None:
    """
    Allowlist first, then argument validation. Returns the reason to block the call, or None.
    """
    if not tool_guardrail(agent, tool):
        return f"The {agent} agent is not allowed to use {tool}."
    try:
        TOOL_REQUESTS[tool].model_validate(args)
    except ValidationError as error:
        return validation_message(error)
    return None


def redact_pii(text: str) -> str:
    for _pattern, _label in ((_EMAIL, "[EMAIL]"), (_CARD, "[CARD]"), (_PHONE, "[PHONE]")):
        text = _pattern.sub(_label, text)
    return text
