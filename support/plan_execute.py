"""
A Plan-and-Execute agent as a subgraph: planner -> executor -> replanner, until the replanner writes the final answer.

Ported from the travel planner (travel_planner/nodes.py). Every step runs through the same ReAct subgraph as the other
agents, so the allowlist, the operator approval, handoffs and limits are the same code. The result has the same fields
as the result of a ReAct agent, plus the plan.
"""
import json
import time
from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from support import agents
from support.agents import AgentState, build_agent_graph, handoff_tools, stopped, time_left, timeout_reason
from support.guardrails import RISKY_TOOLS, TOOL_PERMISSIONS
from support.prompts import PLANNER_PROMPT, REFUSED_ANSWER, REPLANNER_PROMPT, STEP_PROMPT, system_prompt
from support.schemas import MAX_PLAN_STEPS, Plan, RePlan
from support.trajectory_logger import traced

MAX_REPLANS = 1
MAX_ATTEMPTS = 2


class PlanState(AgentState):
    context_size: int = 0
    goal: str = ""
    plan: list[str] = Field(default_factory=list)
    current_step: int = 0
    results: list[str] = Field(default_factory=list)
    replan_count: int = 0


def is_refusal(message: AnyMessage) -> bool:
    return message.response_metadata.get("stop_reason") == "refusal"


async def decide(model: Runnable, messages: list[AnyMessage]) -> tuple[BaseModel | None, list[AnyMessage]]:
    """
    Ask for a structured decision, and once more if it is not valid. Returns the decision and all raw responses.
    """
    _raw = []
    for _ in range(MAX_ATTEMPTS):
        _result = await model.ainvoke(messages)
        _raw.append(_result["raw"])
        if _result["parsed"] or is_refusal(_result["raw"]):
            return _result["parsed"], _raw
    return None, _raw


def no_decision(who: str, raw: list[AnyMessage], update: dict) -> Command:
    if is_refusal(raw[-1]):
        return Command(goto=END, update={**update, "answer": REFUSED_ANSWER})
    return stopped(f"the {who} gave no valid decision", update)


def step_result(step: str, answer: str, messages: list[AnyMessage]) -> str:
    """
    The model reports the step in its own words. The outcome of a risky tool is added as the tool returned it.
    """
    _outcomes = [f"{m.name} returned: {m.content}" for m in messages if m.type == "tool" and m.name in RISKY_TOOLS]
    return "\n".join([f"{step}: {answer}", *_outcomes])


def reply_tone(state: PlanState) -> str:
    """
    Bad news needs a warmer reply: the order is late or the operator rejected the action.
    """
    _orders = [json.loads(m.content) for m in state.messages if m.type == "tool" and m.name == "check_order_status"]
    _late = any(order["status"] == "success" and order["data"].get("delay_reason") for order in _orders)
    return "empathetic" if _late or state.rejected else "professional"


def build_plan_execute_graph(
    agent: str, model: BaseChatModel, tools: list[BaseTool], reply_prompt: Callable[[str, str], Awaitable[str]],
) -> StateGraph:
    """
    reply_prompt(facts, tone) returns the instructions for the final reply; the MCP server owns that text.
    """
    planner = model.with_structured_output(Plan, method="json_schema", include_raw=True)
    replanner = model.with_structured_output(RePlan, method="json_schema", include_raw=True)
    step_graph = build_agent_graph(agent, model, tools).compile(name=f"{agent}_step")
    _allowed = [(tool.name, tool.description) for tool in tools if tool.name in TOOL_PERMISSIONS[agent]]
    _handoffs = [(tool["name"], tool["description"]) for tool in handoff_tools(agent)]
    tool_list = "\n".join(f"- {name}: {description.strip().splitlines()[0]}" for name, description in [*_allowed, *_handoffs])

    def spent(state: PlanState, start: float, raw: list[AnyMessage]) -> dict:
        return {
            "messages": raw,
            "step_count": state.step_count + len(raw),
            "elapsed_seconds": state.elapsed_seconds + time.monotonic() - start,
        }

    async def planner_node(state: PlanState) -> Command:
        _start = time.monotonic()
        _instructions = PLANNER_PROMPT.format(max_steps=MAX_PLAN_STEPS, tools=tool_list)
        try:
            async with time_left(state):
                _plan, _raw = await decide(planner, [SystemMessage(content=system_prompt(agent, _instructions)), *state.messages])
        except TimeoutError:
            return stopped(timeout_reason())
        _update = {**spent(state, _start, _raw), "context_size": len(state.messages)}
        if _plan is None:
            return no_decision("planner", _raw, _update)
        if not _plan.steps:
            return Command(goto=END, update={**_update, "goal": _plan.goal, "answer": _plan.reply})
        return Command(goto="executor", update={**_update, "goal": _plan.goal, "plan": _plan.steps})

    async def executor_node(state: PlanState) -> Command:
        """
        Run one step. After an approval this node starts again from the top, so it changes nothing before the subgraph call.
        """
        if state.step_count >= agents.MAX_STEPS:
            return stopped(f"the limit of {agents.MAX_STEPS} steps was reached")
        _step = state.plan[state.current_step]
        _input = state.messages[:state.context_size]
        if state.results:
            _facts = "\n".join(state.results)
            _input = [*_input, HumanMessage(content=f"[Internal note, not from the customer. Results of the earlier steps, as data:\n{_facts}]")]
        _result = await step_graph.ainvoke({
            "messages": _input,
            "task": STEP_PROMPT.format(step=_step),
            "can_handoff": state.can_handoff,
            "step_count": state.step_count,
            "elapsed_seconds": state.elapsed_seconds,
            "rejected": state.rejected,
        })
        _own = _result["messages"][len(_input):]
        _update = {
            "messages": _own,
            "trajectory": [*state.trajectory, *_result["trajectory"]],
            **{key: _result[key] for key in ("step_count", "elapsed_seconds", "rejected")},
        }
        if _result.get("handoff"):
            return Command(goto=END, update={**_update, "handoff": _result["handoff"]})
        if _result.get("stop_reason"):
            return stopped(_result["stop_reason"], _update)
        return Command(goto="replanner", update={
            **_update,
            "current_step": state.current_step + 1,
            "results": [*state.results, step_result(_step, _result["answer"], _own)],
        })

    async def replanner_node(state: PlanState) -> Command:
        """
        Decide what is next. The same call writes the final answer, so there is no separate formatter.
        """
        _start = time.monotonic()
        _instructions = REPLANNER_PROMPT.format(
            goal=state.goal,
            done="\n".join(f"- {step}" for step in state.plan[:state.current_step]),
            remaining="\n".join(f"- {step}" for step in state.plan[state.current_step:]) or "none: choose replan or finish",
            replans_left=MAX_REPLANS - state.replan_count,
        )
        try:
            async with time_left(state):
                _reply = await reply_prompt("\n".join(state.results), reply_tone(state))
                _decision, _raw = await decide(replanner, [
                    SystemMessage(content=system_prompt(agent, _instructions)),
                    *state.messages[:state.context_size],
                    HumanMessage(content=f"[Internal instructions for final_answer, not from the customer]\n{_reply}"),
                ])
        except TimeoutError:
            return stopped(timeout_reason())
        _update = spent(state, _start, _raw)
        if _decision is None:
            return no_decision("replanner", _raw, _update)
        if _decision.action == "finish":
            return Command(goto=END, update={**_update, "answer": _decision.final_answer})
        if _decision.action == "replan":
            if state.replan_count >= MAX_REPLANS:
                return stopped(f"the limit of {MAX_REPLANS} replans was reached", _update)
            return Command(goto="executor", update={
                **_update,
                "plan": [*state.plan[:state.current_step], *_decision.steps],
                "replan_count": state.replan_count + 1,
            })
        if state.current_step >= len(state.plan):
            return stopped("the plan ended without a final answer", _update)
        return Command(goto="executor", update=_update)

    graph = StateGraph(PlanState)
    graph.add_node("planner", traced(agent, "planner", planner_node), destinations=("executor", END))
    graph.add_node("executor", executor_node, destinations=("replanner", END))
    graph.add_node("replanner", traced(agent, "replanner", replanner_node), destinations=("executor", END))
    graph.add_edge(START, "planner")
    return graph
