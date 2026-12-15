import time
from datetime import date
from typing import Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.prebuilt import ToolNode
from langgraph.graph import END
from langgraph.types import Command

from hitl import is_risky, review_tool_calls
from safety import get_stop_reason
from tools import (
    search_web,
    get_weather,
    find_appartments,
    find_flights,
    book_appartment,
    book_flight,
)
from rag import search_knowledge
from schemas import AgentResponse, Plan, RePlan, PlanExecState

load_dotenv()

### -------------------------------------- ### LLM ### -------------------------------------- ###
model = ChatAnthropic(model="claude-haiku-5-5", timeout=30, max_retries=3, max_tokens=10_000)

tools = [search_web, get_weather, find_appartments, find_flights, search_knowledge, book_flight, book_appartment]
model_w_tools = model.bind_tools(tools)
tool_node = ToolNode(tools)
planner = model.with_structured_output(Plan).with_retry(stop_after_attempt=3)
replanner = model.with_structured_output(RePlan).with_retry(stop_after_attempt=3)

FINAL_ANSWER = "final_answer"
HISTORY_MAX_TOKENS = 2_000


def system_prompt() -> SystemMessage:
    return SystemMessage(content=f"You are a travel assistant. Today is {date.today().strftime('%A, %Y-%m-%d')}.")

def conversation_history(messages: list[AnyMessage]) -> list[AnyMessage]:
    _turns = [
        m for m in messages
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and m.name == FINAL_ANSWER)
    ]
    return trim_messages(
        _turns,
        max_tokens=HISTORY_MAX_TOKENS,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
    )

### ---------------------------------- ### STOP NODE ### ---------------------------------- ###
async def stop_node(state: PlanExecState) -> dict:
    reason = get_stop_reason(state.messages, state.step_count, state.elapsed_seconds)
    observations = [m for m in state.messages if isinstance(m, ToolMessage)]
    answer = f"Stopped after {state.step_count} steps: {reason}."
    if observations:
        answer += "\nPartial results:\n" + "\n".join(f"- {m.name}: {m.content[:300]}" for m in observations)
    sources = sorted({m.name for m in observations})
    return {
        "stop_reason": reason,
        "response": AgentResponse(answer=answer, confidence=0, sources=sources),
        "messages": [AIMessage(content=answer, name=FINAL_ANSWER)]
    }

### ----------------------------- ### PLANNER NODE
async def planner_node(state: PlanExecState) -> Command[Literal["executor", "__end__"]]:
    _prompt = (
        f"Create a plan to complete the latest user request above.\n"
        f"If it refers to earlier turns of the conversation (e.g. 'And in Warsaw?'), resolve the reference "
        f"and state the goal as a self-contained task.\n"
        f"You cannot ask the user questions: make reasonable assumptions instead.\n"
        f"Split into small steps ensuring that each step execution is possible.\n"
        f"Take into account that for execution it will be such tools available:\n"
        f"""{"\n".join([f"name {tool.name}:{tool.description}" for tool in tools])}"""
    )
    _plan = await planner.ainvoke([system_prompt(), *conversation_history(state.messages), HumanMessage(content=_prompt)])
    if _plan.possible:
        return Command(
            goto="executor",
            update= {
                "plan": _plan.steps,
                "current_step_num": 0,
                "results": [],
                "messages": [AIMessage(content=f"Created plan: {_plan.steps}")],
                "goal": _plan.goal
            }
        )
    _answer = f"The task cannot be completed with the available tools. Goal: {_plan.goal}"
    return Command(
        goto=END,
        update={
            "completed": True,
            "response": AgentResponse(answer=_answer, confidence=0, sources=[]),
            "messages": [AIMessage(content=_answer, name=FINAL_ANSWER)]
        }
    )

### ----------------------------- ### EXECUTOR NODE
async def executor_node(state: PlanExecState) -> Command[Literal["replanner", "human_approval", "stop"]]:
    _step_num = state.current_step_num
    _plan = state.plan

    if _step_num >= len(_plan):
        return Command(goto="replanner")

    _node_started = time.monotonic()
    _current_step = _plan[_step_num]
    _step_count = state.step_count + 1

    _prompt = (
        f"Execute the step: {_current_step}.\n"
        + (f"Previous results: {state.results}" if state.results else "")
    )
    _response = await model_w_tools.ainvoke([system_prompt(), HumanMessage(content=_prompt)])
    _messages = [_response]

    if _response.tool_calls:
        _elapsed = state.elapsed_seconds + time.monotonic() - _node_started
        if get_stop_reason([*state.messages, _response], _step_count, _elapsed):
            return Command(
                goto="stop",
                update={"messages": _messages, "step_count": _step_count}
            )
        if any(is_risky(_tc) for _tc in _response.tool_calls):
            return Command(
                goto="human_approval",
                update={"messages": _messages, "step_count": _step_count}
            )
        _tool_messages = (await tool_node.ainvoke({"messages": [_response]}))["messages"]
        return complete_step(state, _messages + _tool_messages, step_count=_step_count)

    return complete_step(state, _messages, result=_response.text, step_count=_step_count)

### ----------------------------- ### HUMAN APPROVAL NODE
def approval_note(original: dict, approved: dict) -> str:
    _changes = {key: value for key, value in approved["args"].items() if original["args"].get(key) != value}
    if _changes:
        return f"Approved by the user with these edits made by the user on purpose: {_changes}."
    return "Approved by the user."


async def human_approval_node(state: PlanExecState) -> Command[Literal["replanner"]]:
    _request = state.messages[-1]
    _approved, _rejected = review_tool_calls(_request.tool_calls)

    _tool_messages = (await tool_node.ainvoke({"messages": [AIMessage(content="", tool_calls=_approved)]}))["messages"] if _approved else []
    _original = {_tc["id"]: _tc for _tc in _request.tool_calls}
    _approved_by_id = {_tc["id"]: _tc for _tc in _approved}
    _tool_messages = [
        m.model_copy(update={"content": f"{approval_note(_original[m.tool_call_id], _approved_by_id[m.tool_call_id])} Result: {m.content}"})
        if is_risky(_original[m.tool_call_id]) else m
        for m in _tool_messages
    ]
    _edited = _approved_by_id
    _reviewed_request = _request.model_copy(update={"tool_calls": [_edited.get(_tc["id"], _tc) for _tc in _request.tool_calls]})
    return complete_step(state, [_reviewed_request, *_tool_messages, *_rejected])

### ----------------------------- ### STEP COMPLETION
def complete_step(state: PlanExecState, messages: list[AnyMessage], result: str | None = None, **update) -> Command[Literal["replanner"]]:
    _step_num = state.current_step_num
    _result = result if result is not None else "\n".join(
        f"{m.name}: {m.content}" for m in messages if isinstance(m, ToolMessage)
    )
    return Command(
        goto="replanner",
        update={
            **update,
            "current_step_num": _step_num + 1,
            "results": [*state.results, f"step {_step_num+1}: {_result}"],
            "messages": [*messages, AIMessage(content=f"Completed step {_step_num+1}: {_result}")]
        }
    )

### ----------------------------- ### REPLANER NODE
async def replanner_node(state: PlanExecState) -> Command[Literal["executor", "__end__"]]:
    _step_num = state.current_step_num
    _plan = state.plan
    _results = state.results
    _remaining = _plan[_step_num:]

    _prompt = (
        f"Task: {state.goal}\n"
        f"Evaluate the execution progress:\n"
        f"Plan: {_plan}\n"
        f"Completed steps: {_step_num}/{len(_plan)}\n"
        f"Completed steps results: {_results}\n"
        f"Remaining steps: {_remaining}\n"
        f"Decide: continue (next step), replan (adjust the plan), finish (all done and can finish)?\n"
        f"If replan, updated_steps must contain only the steps still to be done.\n"
        f"If finish, fill final_answer with the final answer to the task based on the results.\n"
        f"If a result says an action was rejected by the user, never retry it: replan without it or finish "
        f"and tell the user it was not done.\n"
        f"If a result says the user edited an action before approving it, the edits are the user's decision and "
        f"override the original request: report them as the user's choice, not as an error.\n"
        + ("" if _remaining else "No steps remain: replan or finish.\n")
    )
    _response = await replanner.ainvoke([system_prompt(), *conversation_history(state.messages), HumanMessage(content=_prompt)])

    if _response.action == "replan" and _response.updated_steps:
        return Command(
            goto="executor",
            update={
                "plan": _response.updated_steps,
                "current_step_num": 0,
                "replan_count": state.replan_count + 1,
                "messages": [AIMessage(content=f"Replanned: {_response.reasoning} New plan: {_response.updated_steps}")]
            }
        )
    if _response.action == "finish" or not _remaining:
        _final = AgentResponse(
            answer=_response.final_answer or "\n".join(_results) or _response.reasoning,
            confidence=_response.confidence if _response.final_answer else 0,
            sources=_response.sources
        )
        return Command(
            goto=END,
            update={
                "completed": True,
                "response": _final,
                "messages": [AIMessage(content=_final.answer, name=FINAL_ANSWER)]
            }
        )
    return Command(goto="executor")
