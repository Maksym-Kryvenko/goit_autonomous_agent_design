"""
The multi-agent support graph: input guard -> supervisor -> specialists -> output guard.

The supervisor routes with a conditional edge. The input guard and handoffs between specialists use Command.
A node must use only one of the two: with both, both targets would run.
"""
import time
from collections.abc import Awaitable, Callable
from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, RemoveMessage, SystemMessage, trim_messages
from langchain_core.tools import BaseTool
from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field

from support.agents import HANDOFFS, build_agent_graph, stopped_update, time_left, timeout_reason
from support.guardrails import RateLimiter, check_input, redact_pii
from support.plan_execute import build_plan_execute_graph
from support.prompts import HANDOFF_PROMPT, ROLES, blocked_answer, language_rule
from support.schemas import RouteDecision
from support.trajectory_logger import traced

MAX_HANDOFFS = 2
HISTORY_MAX_MESSAGES = 20
PLAN_FIELDS = ("plan", "current_step", "results")


class SupportState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]
    run_id: str = ""
    trajectory: list[dict] = Field(default_factory=list)
    current_agent: str | None = None
    route_reason: str | None = None
    completed: bool = False
    route: list[str] = Field(default_factory=list)
    handoff: dict | None = None
    plan: list[str] = Field(default_factory=list)
    current_step: int = 0
    results: list[str] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    step_count: int = 0
    elapsed_seconds: float = 0
    stop_reason: str | None = None
    tool_log: list[dict] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    blocked: list[str] = Field(default_factory=list)
    answer: str | None = None


def agent_context(state: SupportState) -> list[AnyMessage]:
    """
    The conversation as an agent sees it: earlier questions and answers, and the current question.
    """
    return trim_messages(state.messages, max_tokens=HISTORY_MAX_MESSAGES, token_counter=len, strategy="last", start_on="human")


def agent_brief(state: SupportState) -> str:
    """
    What our own code and the previous agent tell this agent. It goes to the system prompt, where a customer cannot write.
    """
    _parts = [language_rule(state.messages[-1].text)]
    if state.handoff:
        _parts.append(HANDOFF_PROMPT.format(source=state.handoff["from"], note=state.handoff["note"]))
    return "\n\n".join(part for part in _parts if part)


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


def input_guard_node(limiter: RateLimiter):
    async def node(state: SupportState) -> Command:
        """
        Runs once per customer message, before any LLM call. A resumed approval does not come here, so it is not counted.
        """
        _allowed = limiter.allow(get_config()["configurable"]["thread_id"])
        _reasons = check_input(state.messages[-1].text) if _allowed else ["rate_limit"]
        if _reasons:
            return Command(goto="output_guard", update={"blocked": _reasons, "answer": blocked_answer(_reasons)})
        return Command(goto="supervisor")
    return node


def supervisor_node(model: BaseChatModel):
    router = model.with_structured_output(RouteDecision, method="json_schema", include_raw=True)

    async def node(state: SupportState) -> dict:
        """
        Choose the agent. A refusal or an unusable decision goes to general, which asks the customer what they need.
        """
        _start = time.monotonic()
        try:
            async with time_left(state):
                _result = await router.ainvoke([SystemMessage(content=ROLES["supervisor"]), *agent_context(state)])
        except TimeoutError:
            return {"route": ["supervisor"], "completed": True, **stopped_update(timeout_reason())}
        return {
            "route": ["supervisor"],
            "current_agent": _result["parsed"].action if _result["parsed"] else "general",
            "route_reason": _result["parsed"].reasoning if _result["parsed"] else "the supervisor gave no valid route",
            "step_count": state.step_count + 1,
            "elapsed_seconds": state.elapsed_seconds + time.monotonic() - _start,
            "usage": add_usage(state.usage, [_result["raw"]]),
        }
    return node


def next_agent(state: SupportState) -> str:
    return "output_guard" if state.completed else state.current_agent


async def output_guard_node(state: SupportState) -> dict:
    """
    Redact personal data. A blocked question leaves the history, so no agent reads it in a later turn.
    """
    _answer = redact_pii(state.answer)
    if state.blocked:
        return {"answer": _answer, "completed": True, "messages": [RemoveMessage(id=state.messages[-1].id)]}
    return {"answer": _answer, "completed": True, "messages": [AIMessage(content=_answer)]}


def agent_node(name: str, subgraph):
    """
    Run one agent. It does not matter here whether the agent is a ReAct loop or Plan-and-Execute.
    """
    async def node(state: SupportState) -> Command:
        _context = agent_context(state)
        _result = await subgraph.ainvoke({
            "messages": _context,
            "brief": agent_brief(state),
            "step_count": state.step_count,
            "elapsed_seconds": state.elapsed_seconds,
            "can_handoff": len(state.route) - 1 < MAX_HANDOFFS,
            "visited": state.route,
            "rejected": state.rejected,
        })
        _own = _result["messages"][len(_context):]
        return Command(
            goto=_result["handoff"]["to"] if _result.get("handoff") else "output_guard",
            update={
                "current_agent": name,
                "route": [*state.route, name],
                "handoff": _result.get("handoff"),
                "step_count": _result["step_count"],
                "elapsed_seconds": _result["elapsed_seconds"],
                "stop_reason": _result.get("stop_reason"),
                "trajectory": [*state.trajectory, *_result["trajectory"]],
                "tool_log": [*state.tool_log, *tool_records(name, _own)],
                "usage": add_usage(state.usage, _own),
                "answer": _result.get("answer"),
                "rejected": _result["rejected"],
                **{key: _result[key] for key in PLAN_FIELDS if key in _result},
            },
        )
    return node


def build_support_graph(
    model: BaseChatModel, tools: list[BaseTool], faq_index: str, reply_prompt: Callable[[str, str], Awaitable[str]],
    limiter: RateLimiter | None = None,
) -> StateGraph:
    """
    Billing plans its work, because a refund takes several checks in the right order. The other agents are ReAct loops.
    """
    contexts = {"researcher": f"Articles in the FAQ:\n{faq_index}"}
    graph = StateGraph(SupportState)
    graph.add_node("input_guard", traced("system", "input_guard", input_guard_node(limiter or RateLimiter())), destinations=("supervisor", "output_guard"))
    graph.add_node("supervisor", traced("supervisor", "supervisor", supervisor_node(model)))
    for _name, _targets in HANDOFFS.items():
        if _name == "billing":
            _agent = build_plan_execute_graph(_name, model, tools, reply_prompt)
        else:
            _agent = build_agent_graph(_name, model, tools, contexts.get(_name, ""))
        graph.add_node(_name, agent_node(_name, _agent.compile(name=_name)), destinations=(*_targets, "output_guard"))
    graph.add_node("output_guard", traced("system", "output_guard", output_guard_node))
    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges("supervisor", next_agent, [*HANDOFFS, "output_guard"])
    graph.add_edge("output_guard", END)
    return graph
