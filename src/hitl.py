from langchain_core.messages import ToolCall, ToolMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from schemas import HumanDecision
from tools import book_appartment, book_flight, error_json

RISKY_TOOLS = {tool.name: tool for tool in [book_flight, book_appartment]}


def is_risky(tool_call: ToolCall) -> bool:
    return tool_call["name"] in RISKY_TOOLS


def rejection(tool_call: ToolCall, reason: str) -> ToolMessage:
    return ToolMessage(
        content=error_json(tool_call["name"], f"Rejected by the user: {reason}. The action was NOT executed."),
        tool_call_id=tool_call["id"],
        name=tool_call["name"],
        status="error",
    )


def ask_human(tool_call: ToolCall) -> HumanDecision:
    _answer = interrupt({
        "tool": tool_call["name"],
        "args": tool_call["args"],
        "message": (
            f"Approve the irreversible action?\n"
            f"Tool: {tool_call['name']}\n"
            + "\n".join(f"  {key}: {value}" for key, value in tool_call["args"].items())
        ),
        "options": ["approve", "reject", "edit"],
    })
    try:
        return HumanDecision.model_validate(_answer)
    except ValidationError as error:
        return HumanDecision(action="reject", reason=f"unclear decision {_answer!r}: {error.errors()[0]['msg']}")


def review_tool_calls(tool_calls: list[ToolCall]) -> tuple[list[ToolCall], list[ToolMessage]]:
    _approved, _rejected = [], []
    for _tool_call in tool_calls:
        if not is_risky(_tool_call):
            _approved.append(_tool_call)
            continue

        _decision = ask_human(_tool_call)
        if _decision.action == "reject":
            _rejected.append(rejection(_tool_call, _decision.reason or "no reason given"))
            continue

        if _decision.action == "edit":
            _args = {**_tool_call["args"], **_decision.args}
            try:
                RISKY_TOOLS[_tool_call["name"]].args_schema.model_validate(_args)
            except ValidationError as error:
                _rejected.append(rejection(_tool_call, f"edited args are invalid: {error.errors()[0]['msg']}"))
                continue
            _tool_call = {**_tool_call, "args": _args}

        _approved.append(_tool_call)
    return _approved, _rejected
