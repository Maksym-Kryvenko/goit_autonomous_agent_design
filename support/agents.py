"""
One support agent as a LangGraph subgraph: agent <-> tools, with human approval for risky tools.

Each agent works on its own private messages. The parent graph shares only customer questions and final answers.
"""
import json
from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ValidationError

from support.guardrails import RISKY_TOOLS, TOOL_PERMISSIONS, check_tool_call, sanitize_tool_output
from support.prompts import REFUSED_ANSWER, STOPPED_ANSWER, system_prompt
from support.schemas import HumanDecision, error_json

MAX_STEPS = 12
HANDOFF_PREFIX = "transfer_to_"
EDITABLE_ARGS = {"reason"}

HANDOFFS: dict[str, dict[str, str]] = {
    "triage": {
        "orders": "order status, tracking, late delivery, changing an order",
        "billing": "payments, invoices, discounts, a refund the customer has decided on",
        "tech": "website problems, login, errors, partner API",
    },
    "orders": {
        "billing": "the customer has chosen a refund or asks about a payment",
        "tech": "the problem is in the website, not in the order",
    },
    "billing": {"orders": "the customer asks about delivery or order status"},
    "tech": {
        "orders": "the customer asks about delivery or order status",
        "billing": "the customer asks about a payment or a refund",
    },
}


class AgentState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]
    can_handoff: bool = True
    step_count: int = 0
    answer: str | None = None
    handoff: dict | None = None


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


def build_agent_graph(agent: str, model: BaseChatModel, tools: list[BaseTool]) -> StateGraph:
    allowed = {tool.name: tool for tool in tools if tool.name in TOOL_PERMISSIONS[agent]}
    model_w_tools = model.bind_tools([*allowed.values(), *handoff_tools(agent)])
    risky = RISKY_TOOLS & TOOL_PERMISSIONS[agent]
    targets = {f"{HANDOFF_PREFIX}{target}": target for target in HANDOFFS[agent]}

    async def run_tool(tool_call: ToolCall) -> str:
        _name, _args = tool_call["name"], tool_call["args"]
        if _name in targets:
            return error_json(_name, "The transfer limit is reached. Help the customer yourself as far as you can.")
        _blocked = check_tool_call(agent, _name, _args)
        if _blocked:
            return error_json(_name, _blocked)
        try:
            return sanitize_tool_output(content_text(await allowed[_name].ainvoke(_args)))
        except Exception as error:
            return error_json(_name, f"The tool failed: {error}")

    async def agent_node(state: AgentState) -> Command:
        _response = await model_w_tools.ainvoke([SystemMessage(content=system_prompt(agent)), *state.messages])
        _update = {"messages": [_response], "step_count": state.step_count + 1}

        if _response.response_metadata.get("stop_reason") == "refusal":
            return Command(goto=END, update={**_update, "answer": REFUSED_ANSWER})
        if not _response.tool_calls:
            return Command(goto=END, update={**_update, "answer": _response.text or STOPPED_ANSWER})

        _handoff = next((call for call in _response.tool_calls if call["name"] in targets), None)
        if _handoff and state.can_handoff:
            return Command(goto=END, update={
                **_update,
                "handoff": {"from": agent, "to": targets[_handoff["name"]], "note": str(_handoff["args"].get("note", ""))},
            })
        if _update["step_count"] >= MAX_STEPS:
            return Command(goto=END, update={**_update, "answer": STOPPED_ANSWER})
        if any(call["name"] in risky for call in _response.tool_calls):
            return Command(goto="human_approval", update=_update)
        return Command(goto="tools", update=_update)

    async def tools_node(state: AgentState) -> Command:
        _calls = state.messages[-1].tool_calls
        return Command(goto="agent", update={"messages": [tool_message(call, await run_tool(call)) for call in _calls]})

    async def review(tool_call: ToolCall) -> tuple[ToolCall, str | None]:
        """
        Ask the operator about one risky call. Returns the call to run and an error JSON if it must not run.
        """
        _name, _args = tool_call["name"], tool_call["args"]
        _blocked = check_tool_call(agent, _name, _args)
        if _blocked:
            return tool_call, error_json(_name, _blocked)

        _order = json.loads(await run_tool({"name": "check_order_status", "args": {"order_id": _args["order_id"]}, "id": "preview"}))
        if _order["status"] == "error":
            return tool_call, error_json(_name, _order["error"])

        _answer = interrupt({
            "tool": _name,
            "args": _args,
            "amount": _order["data"]["total"],
            "currency": _order["data"]["currency"],
            "order_status": _order["data"]["status"],
            "already_refunded": _order["data"]["refunded"],
            "options": ["approve", "reject", "edit"],
            "editable_args": sorted(EDITABLE_ARGS),
        })
        try:
            _decision = HumanDecision.model_validate(_answer)
        except ValidationError:
            _decision = HumanDecision(action="reject", reason="the decision was unclear")

        if _decision.action == "reject":
            return tool_call, error_json(_name, f"Rejected by the operator: {_decision.reason or 'no reason given'}. The refund was NOT made.")
        if _decision.action == "edit":
            _edited = {**_args, **_decision.args}
            _invalid = check_tool_call(agent, _name, _edited)
            if not set(_decision.args) <= EDITABLE_ARGS:
                _invalid = f"Only these arguments can be edited: {', '.join(sorted(EDITABLE_ARGS))}."
            if _invalid:
                return tool_call, error_json(_name, f"The operator's edit is not valid: {_invalid} The refund was NOT made.")
            return {**tool_call, "args": _edited}, None
        return tool_call, None

    async def human_approval_node(state: AgentState) -> Command:
        _reviewed = [
            await review(call) if call["name"] in risky else (call, None)
            for call in state.messages[-1].tool_calls
        ]
        return Command(goto="agent", update={
            "messages": [tool_message(call, error or await run_tool(call)) for call, error in _reviewed],
        })

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node, destinations=("tools", "human_approval", END) if risky else ("tools", END))
    graph.add_node("tools", tools_node, destinations=("agent",))
    if risky:
        graph.add_node("human_approval", human_approval_node, destinations=("agent",))
    graph.add_edge(START, "agent")
    return graph
