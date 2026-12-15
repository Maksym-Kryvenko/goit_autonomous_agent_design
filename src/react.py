import time
from datetime import date
from typing import Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from hitl import RISKY_TOOLS, is_risky, review_tool_calls
from logger import TrajectoryLogger
from rag import search_knowledge
from safety import get_stop_reason
from schemas import ReActState
from tools import (
    add_note,
    book_appartment,
    book_flight,
    calculate_budget,
    convert_currency,
    error_json,
    find_appartments,
    find_flights,
    get_weather,
    invalid_args_json,
    search_web,
)

load_dotenv()

### -------------------------------------- ### LLM ### -------------------------------------- ###
model = ChatAnthropic(model="claude-haiku-5-5", timeout=30, max_retries=3, max_tokens=10_000)

tools = [
    search_web,
    get_weather,
    find_appartments,
    find_flights,
    convert_currency,
    calculate_budget,
    search_knowledge,
    book_flight,
    book_appartment,
]
model_w_tools = model.bind_tools(tools)
tool_node = ToolNode(tools, handle_tool_errors=invalid_args_json)

logger = TrajectoryLogger()


def system_prompt() -> SystemMessage:
    return SystemMessage(content=f"You are a travel assistant. Today is {date.today().strftime('%A, %Y-%m-%d')}.")


def current_run(messages: list[AnyMessage]) -> list[AnyMessage]:
    _last_query = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    return messages[_last_query:]

### ---------------------------------- ### AGENT NODE ### ---------------------------------- ###
async def agent_node(state: ReActState) -> Command[Literal["tools", "human_approval", "stop", "__end__"]]:
    _started = time.monotonic()
    _response = await model_w_tools.ainvoke([system_prompt(), *state.messages])
    _step_count = state.step_count + 1
    _update = {"messages": [_response], "step_count": _step_count}

    if not _response.tool_calls:
        return Command(goto=END, update={**_update, "answer": _response.text})

    _elapsed = state.elapsed_seconds + time.monotonic() - _started
    if get_stop_reason(current_run([*state.messages, _response]), _step_count, _elapsed):
        return Command(goto="stop", update=_update)
    if any(is_risky(_tc) for _tc in _response.tool_calls):
        return Command(goto="human_approval", update=_update)
    return Command(goto="tools", update=_update)

### ---------------------------------- ### TOOLS NODE ### ---------------------------------- ###
async def tools_node(state: ReActState) -> Command[Literal["agent"]]:
    _tool_messages = (await tool_node.ainvoke({"messages": [state.messages[-1]]}))["messages"]
    return Command(goto="agent", update={"messages": _tool_messages})

### ----------------------------- ### HUMAN APPROVAL NODE ### ----------------------------- ###
def approval_note(original: dict, approved: dict) -> str:
    _changes = {key: value for key, value in approved["args"].items() if original["args"].get(key) != value}
    if _changes:
        return f"Approved by the user with these edits made by the user on purpose: {_changes}."
    return "Approved by the user."


async def human_approval_node(state: ReActState) -> Command[Literal["agent"]]:
    _request = state.messages[-1]
    _approved, _rejected = review_tool_calls(_request.tool_calls)

    _tool_messages = (await tool_node.ainvoke({"messages": [AIMessage(content="", tool_calls=_approved)]}))["messages"] if _approved else []
    _original = {_tc["id"]: _tc for _tc in _request.tool_calls}
    _approved_by_id = {_tc["id"]: _tc for _tc in _approved}
    _tool_messages = [
        m.model_copy(update={"content": add_note(m.content, approval_note(_original[m.tool_call_id], _approved_by_id[m.tool_call_id]))})
        if is_risky(_original[m.tool_call_id]) else m
        for m in _tool_messages
    ]
    _reviewed_request = _request.model_copy(update={"tool_calls": [_approved_by_id.get(_tc["id"], _tc) for _tc in _request.tool_calls]})
    return Command(goto="agent", update={"messages": [_reviewed_request, *_tool_messages, *_rejected]})

### ---------------------------------- ### STOP NODE ### ---------------------------------- ###
async def stop_node(state: ReActState) -> dict:
    _run = current_run(state.messages)
    reason = get_stop_reason(_run, state.step_count, state.elapsed_seconds)
    skipped = [
        ToolMessage(
            content=error_json(_tc["name"], f"Not executed: the agent was stopped because {reason}."),
            tool_call_id=_tc["id"],
            name=_tc["name"],
            status="error",
        )
        for _tc in state.messages[-1].tool_calls
    ]
    observations = [m for m in _run if isinstance(m, ToolMessage)]
    answer = f"Stopped after {state.step_count} steps: {reason}."
    if observations:
        answer += "\nPartial results:\n" + "\n".join(f"- {m.name}: {m.content[:300]}" for m in observations)
    return {
        "stop_reason": reason,
        "answer": answer,
        "messages": [*skipped, AIMessage(content=answer)],
    }

### ----------------------------------- ### GRAPH ### ------------------------------------ ###
def build_react_graph() -> StateGraph:
    graph = StateGraph(ReActState)
    graph.add_node("agent", logger.wrap("react.agent", agent_node))
    graph.add_node("tools", logger.wrap("react.tools", tools_node))
    graph.add_node("human_approval", logger.wrap("react.human_approval", human_approval_node))
    graph.add_node("stop", logger.wrap("react.stop", stop_node))
    graph.add_edge(START, "agent")
    graph.add_edge("stop", END)
    return graph


react_subgraph = build_react_graph().compile(name="react")


def step_result(result: dict) -> str:
    _decisions = [
        f"{m.name}: {m.content}" for m in result["messages"]
        if isinstance(m, ToolMessage) and m.name in RISKY_TOOLS
    ]
    if not _decisions:
        return result["answer"]
    return f"{result['answer']}\nHuman decisions on risky actions:\n" + "\n".join(_decisions)
