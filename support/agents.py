"""
One support agent as a LangGraph subgraph: agent <-> tools, with human approval for risky tools.

Each agent works on its own private messages. The parent graph shares only customer questions and final answers.
"""
import asyncio
import json
import time
from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from support.hitl import action_key, apply_decision, approval_request, not_needed
from support.guardrails import RISKY_TOOLS, TOOL_PERMISSIONS, check_tool_call, sanitize_tool_output
from support.prompts import REFUSED_ANSWER, STOPPED_ANSWER, system_prompt
from support.schemas import error_json
from support.trajectory_logger import traced

MAX_STEPS = 24
MAX_REPEATS = 3
RUN_TIMEOUT_SECONDS = 120
HANDOFF_PREFIX = "transfer_to_"

HANDOFFS: dict[str, dict[str, str]] = {
    "orders": {
        "billing": "you have offered both options and the customer has chosen a refund, or the customer asks about a payment",
        "tech": "the problem is in the website, not in the order",
    },
    "billing": {"orders": "the customer asks about delivery or order status"},
    "tech": {
        "orders": "the customer asks about delivery or order status",
        "billing": "the customer asks about a payment or a refund",
    },
    "researcher": {
        "orders": "the customer asks about a specific order",
        "billing": "the customer asks about a specific payment or has chosen a refund",
        "tech": "the customer has a problem with the website, login or the partner API",
    },
    "general": {},
}


class AgentState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]
    brief: str = ""
    task: str = ""
    can_handoff: bool = True
    visited: list[str] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    step_count: int = 0
    elapsed_seconds: float = 0
    answer: str | None = None
    stop_reason: str | None = None
    handoff: dict | None = None
    trajectory: list[dict] = Field(default_factory=list)


def handoff_tools(agent: str) -> list[dict]:
    return [
        {
            "name": f"{HANDOFF_PREFIX}{target}",
            "description": f"Transfer the conversation to the {target} specialist. Use it when: {when}. "
                           "The specialist continues instead of you and sees the customer's messages and your note, but not your tool results.",
            "input_schema": {
                "type": "object",
                "properties": {"note": {"type": "string", "description": "What the customer wants and the facts you have already checked."}},
                "required": ["note"],
            },
        }
        for target, when in HANDOFFS[agent].items()
    ]


def content_text(content) -> str:
    """
    MCP tools return a list of content blocks; plain tools return a string.
    """
    if isinstance(content, str):
        return content
    return "\n".join(block["text"] for block in content if block.get("type") == "text")


def tool_message(tool_call: ToolCall, content: str) -> ToolMessage:
    return ToolMessage(
        content=content,
        tool_call_id=tool_call["id"],
        name=tool_call["name"],
        status="error" if content.startswith('{"status": "error"') else "success",
    )


def get_stop_reason(messages: list[AnyMessage], step_count: int) -> str | None:
    _last_calls = [(call["name"], call["args"]) for m in messages if m.type == "ai" for call in m.tool_calls][-MAX_REPEATS:]
    if len(_last_calls) == MAX_REPEATS and all(call == _last_calls[0] for call in _last_calls):
        return f"the same tool was called with the same arguments {MAX_REPEATS} times in a row"
    if step_count >= MAX_STEPS:
        return f"the limit of {MAX_STEPS} steps was reached"
    return None


def stopped_update(reason: str) -> dict:
    return {"answer": STOPPED_ANSWER, "stop_reason": reason}


def stopped(reason: str, update: dict | None = None) -> Command:
    return Command(goto=END, update={**(update or {}), **stopped_update(reason)})


def timeout_reason() -> str:
    return f"the timeout of {RUN_TIMEOUT_SECONDS} seconds was exceeded"


def time_left(state) -> asyncio.Timeout:
    """
    The limit covers model calls and safe tools of all agents that handle one customer message.
    Approval is not limited: the operator may take any time, and a refund must not be cancelled halfway.
    """
    return asyncio.timeout(max(RUN_TIMEOUT_SECONDS - state.elapsed_seconds, 0))


def build_agent_graph(agent: str, model: BaseChatModel, tools: list[BaseTool], context: str = "") -> StateGraph:
    """
    The system prompt has the role, context (reference data that never changes), state.brief (facts about this message from
    our own code and agents) and state.task (one step of a plan).
    """
    allowed = {tool.name: tool for tool in tools if tool.name in TOOL_PERMISSIONS[agent]}
    _tools = [*allowed.values(), *handoff_tools(agent)]
    model_w_tools = model.bind_tools(_tools) if _tools else model
    risky = RISKY_TOOLS & TOOL_PERMISSIONS[agent]
    targets = {f"{HANDOFF_PREFIX}{target}": target for target in HANDOFFS[agent]}

    async def run_tool(tool_call: ToolCall) -> str:
        _name, _args = tool_call["name"], tool_call["args"]
        if _name in targets:
            return error_json(_name, "This transfer is not possible: the transfer limit is reached, or that specialist has already handled this message. "
                                     "Help the customer yourself as far as you can.")
        _blocked = check_tool_call(agent, _name, _args)
        if _blocked:
            return error_json(_name, _blocked)
        try:
            return sanitize_tool_output(content_text(await allowed[_name].ainvoke(_args)))
        except Exception as error:
            return error_json(_name, f"The tool failed: {error}")

    async def agent_node(state: AgentState) -> Command:
        _start = time.monotonic()
        try:
            async with time_left(state):
                _response = await model_w_tools.ainvoke([SystemMessage(content=system_prompt(agent, context, state.brief, state.task)), *state.messages])
        except TimeoutError:
            return stopped(timeout_reason())
        _update = {
            "messages": [_response],
            "step_count": state.step_count + 1,
            "elapsed_seconds": state.elapsed_seconds + time.monotonic() - _start,
        }

        if _response.response_metadata.get("stop_reason") == "refusal":
            return Command(goto=END, update={**_update, "answer": REFUSED_ANSWER})
        if not _response.tool_calls:
            return Command(goto=END, update={**_update, "answer": _response.text or STOPPED_ANSWER})

        _handoff = next((call for call in _response.tool_calls if call["name"] in targets), None)
        if _handoff and state.can_handoff and targets[_handoff["name"]] not in state.visited:
            return Command(goto=END, update={
                **_update,
                "handoff": {"from": agent, "to": targets[_handoff["name"]], "note": str(_handoff["args"].get("note", ""))},
            })
        _stop_reason = get_stop_reason([*state.messages, _response], _update["step_count"])
        if _stop_reason:
            return stopped(_stop_reason, _update)
        if any(call["name"] in risky for call in _response.tool_calls):
            return Command(goto="human_approval", update=_update)
        return Command(goto="tools", update=_update)

    async def tools_node(state: AgentState) -> Command:
        _start = time.monotonic()
        try:
            async with time_left(state):
                _messages = [tool_message(call, await run_tool(call)) for call in state.messages[-1].tool_calls]
        except TimeoutError:
            return stopped(timeout_reason())
        return Command(goto="agent", update={
            "messages": _messages,
            "elapsed_seconds": state.elapsed_seconds + time.monotonic() - _start,
        })

    async def review(tool_call: ToolCall, rejected: list[str]) -> tuple[ToolCall, str | None]:
        """
        Ask the operator about one risky call. Returns the call to run and an error JSON if it must not run.

        A rejected action is added to rejected, and the operator is not asked about it again for this customer message.
        """
        _name, _args = tool_call["name"], tool_call["args"]
        _blocked = check_tool_call(agent, _name, _args)
        if _blocked:
            return tool_call, error_json(_name, _blocked)
        _key = action_key(_name, _args)
        if _key in rejected:
            return tool_call, error_json(_name, "The operator has already rejected this action. Do not try it again.")

        _order = json.loads(await run_tool({"name": "check_order_status", "args": {"order_id": _args["order_id"]}, "id": "preview"}))
        if _order["status"] == "error":
            return tool_call, error_json(_name, _order["error"])
        _done = not_needed(_order["data"])
        if _done:
            return tool_call, error_json(_name, _done)

        _answer = interrupt(approval_request(_name, _args, _order["data"]))
        _args, _reason = apply_decision(agent, _name, _args, _answer)
        if _reason:
            rejected.append(_key)
            return tool_call, error_json(_name, _reason)
        return {**tool_call, "args": _args}, None

    async def human_approval_node(state: AgentState) -> Command:
        _rejected = list(state.rejected)
        _reviewed = [
            await review(call, _rejected) if call["name"] in risky else (call, None)
            for call in state.messages[-1].tool_calls
        ]
        return Command(goto="agent", update={
            "messages": [tool_message(call, error or await run_tool(call)) for call, error in _reviewed],
            "rejected": _rejected,
        })

    graph = StateGraph(AgentState)
    graph.add_node("agent", traced(agent, "agent", agent_node), destinations=("tools", "human_approval", END) if risky else ("tools", END))
    graph.add_node("tools", traced(agent, "tools", tools_node), destinations=("agent", END))
    if risky:
        graph.add_node("human_approval", traced(agent, "human_approval", human_approval_node), destinations=("agent",))
    graph.add_edge(START, "agent")
    return graph
