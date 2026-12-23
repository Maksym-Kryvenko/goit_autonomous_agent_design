"""
The multi-agent support graph: input guard -> triage -> specialists -> output guard.
"""
from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, trim_messages
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field

from support.agents import HANDOFFS, build_agent_graph
from support.guardrails import detect_injection, redact_pii
from support.prompts import BLOCKED_ANSWER

MAX_HANDOFFS = 3
HISTORY_MAX_MESSAGES = 20


class SupportState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]
    route: list[str] = Field(default_factory=list)
    handoff: dict | None = None
    step_count: int = 0
    elapsed_seconds: float = 0
    stop_reason: str | None = None
    tool_log: list[dict] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    blocked: list[str] = Field(default_factory=list)
    answer: str | None = None


def agent_context(state: SupportState) -> list[AnyMessage]:
    """
    What an agent sees: earlier questions and answers, the current question, and a note from the previous agent.
    """
    _messages = trim_messages(state.messages, max_tokens=HISTORY_MAX_MESSAGES, token_counter=len, strategy="last", start_on="human")
    if state.handoff:
        _messages = [*_messages, HumanMessage(content=(
            f"[Internal note from the {state.handoff['from']} agent, not from the customer: {state.handoff['note']}]"
        ))]
    return _messages


def tool_records(agent: str, messages: list[AnyMessage]) -> list[dict]:
    _results = {m.tool_call_id: m for m in messages if m.type == "tool"}
    return [
        {
            "agent": agent,
            "tool": call["name"],
            "args": call["args"],
            "status": _results[call["id"]].status,
            "result": _results[call["id"]].content,
        }
        for m in messages if m.type == "ai"
        for call in m.tool_calls if call["id"] in _results
    ]


def add_usage(total: dict[str, int], messages: list[AnyMessage]) -> dict[str, int]:
    _calls = [m.usage_metadata or {} for m in messages if m.type == "ai" and m.response_metadata]
    return {
        "llm_calls": total.get("llm_calls", 0) + len(_calls),
        "input_tokens": total.get("input_tokens", 0) + sum(call.get("input_tokens", 0) for call in _calls),
        "output_tokens": total.get("output_tokens", 0) + sum(call.get("output_tokens", 0) for call in _calls),
    }


async def input_guard_node(state: SupportState) -> Command:
    _matches = detect_injection(state.messages[-1].text)
    if _matches:
        return Command(goto="output_guard", update={"blocked": _matches, "answer": BLOCKED_ANSWER})
    return Command(goto="triage")


async def output_guard_node(state: SupportState) -> dict:
    """
    Redact personal data. A blocked question leaves the history, so no agent reads it in a later turn.
    """
    _answer = redact_pii(state.answer)
    if state.blocked:
        return {"answer": _answer, "messages": [RemoveMessage(id=state.messages[-1].id)]}
    return {"answer": _answer, "messages": [AIMessage(content=_answer)]}


def agent_node(name: str, subgraph):
    async def node(state: SupportState) -> Command:
        _context = agent_context(state)
        _result = await subgraph.ainvoke({
            "messages": _context,
            "step_count": state.step_count,
            "elapsed_seconds": state.elapsed_seconds,
            "can_handoff": len(state.route) < MAX_HANDOFFS,
        })
        _own = _result["messages"][len(_context):]
        return Command(
            goto=_result["handoff"]["to"] if _result.get("handoff") else "output_guard",
            update={
                "route": [*state.route, name],
                "handoff": _result.get("handoff"),
                "step_count": _result["step_count"],
                "elapsed_seconds": _result["elapsed_seconds"],
                "stop_reason": _result.get("stop_reason"),
                "tool_log": [*state.tool_log, *tool_records(name, _own)],
                "usage": add_usage(state.usage, _own),
                "answer": _result.get("answer"),
            },
        )
    return node


def build_support_graph(model: BaseChatModel, tools: list[BaseTool]) -> StateGraph:
    graph = StateGraph(SupportState)
    graph.add_node("input_guard", input_guard_node, destinations=("triage", "output_guard"))
    for _name, _targets in HANDOFFS.items():
        _subgraph = build_agent_graph(_name, model, tools).compile(name=_name)
        graph.add_node(_name, agent_node(_name, _subgraph), destinations=(*_targets, "output_guard"))
    graph.add_node("output_guard", output_guard_node)
    graph.add_edge(START, "input_guard")
    graph.add_edge("output_guard", END)
    return graph
