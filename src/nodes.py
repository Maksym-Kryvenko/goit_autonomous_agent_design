from datetime import date
from typing import Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from safety import get_stop_reason
from tools import (
    search_web,
    get_weather,
    find_appartments,
    find_flights
)
from schemas import AgentResponse, Plan, RePlan, PlanExecState

load_dotenv()

### -------------------------------------- ### LLM ### -------------------------------------- ###
model = ChatAnthropic(model="claude-haiku-5-5", timeout=30, max_retries=3, max_tokens=10_000)

tools = [search_web, get_weather, find_appartments, find_flights]
model_w_tools = model.bind_tools(tools)
tool_node = ToolNode(tools)
formatter = model.with_structured_output(AgentResponse)
planner = model.with_structured_output(Plan)
replanner = model.with_structured_output(RePlan)

### ---------------------------------- ### AGENT NODE ### ---------------------------------- ###
def agent_node(state: PlanExecState) -> dict:
    system = SystemMessage(content=f"You are a travel assistant. Today is {date.today()}.")
    response = model_w_tools.invoke([system, *state.messages])
    return {
        "messages": [response],
        "step_count": state.step_count + 1
    }

### ---------------------------------- ### ROUTER NODE ### ---------------------------------- ###
def to_continue(state: PlanExecState) -> Literal["tools", "formatter", "stop"]:
    if not state.messages[-1].tool_calls:
        return "formatter"

    if get_stop_reason(state.messages, state.step_count, state.started_at):
        return "stop"
    return "tools"

### ---------------------------- ### OUTPUT FORMATTER NODE ### ------------------------------- ###
def formatter_node(state: PlanExecState) -> dict:
    request = HumanMessage(content="Return your final answer in the required structure.")
    return {"response": formatter.invoke([*state.messages, request])}

### ---------------------------------- ### STOP NODE ### ---------------------------------- ###
def stop_node(state: PlanExecState) -> dict:
    reason = get_stop_reason(state.messages, state.step_count, state.started_at)
    observations = [m for m in state.messages if isinstance(m, ToolMessage)]
    answer = f"Stopped after {state.step_count} steps: {reason}."
    if observations:
        answer += "\nPartial results:\n" + "\n".join(f"- {m.name}: {m.content[:300]}" for m in observations)
    sources = sorted({m.name for m in observations})
    return {"stop_reason": reason, "response": AgentResponse(answer=answer, confidence=0, sources=sources)}

### ----------------------------- ### PLANNER NODE
def planner_node(state: PlanExecState) -> Command[Literal["executor", "formatter"]]:
    _user_msg = state.messages[-1].content if state.messages else ""
    _prompt = (
        f"Create a plan to complete the task: {_user_msg}.\n"
        f"Split into small steps ensuring that each step execution is possible.\n"
        f"Take into account that for execution it will be such tools available:\n"
        f"""{"\n".join([f"name {tool.name}:{tool.description}" for tool in tools])}"""
    )
    _plan = planner.invoke(_prompt)
    if _plan.possible:
        return Command(
            goto="executor",
            update= {
                "plan": _plan.steps,
                "current_step_num": 0,
                "results": [],
                "messages": [AIMessage(content=f"Created plan: {_plan.steps}")]
            }
        )
    return Command(
        goto="formatter",
        update={
            "completed": True,
            "messages": [AIMessage(content="The task cannot be completed with the available tools.")]
        }
    )

### ----------------------------- ### EXECUTOR NODE
def executor_node(state: PlanExecState) -> Command[Literal["replanner", "formatter", "stop"]]:
    _step_num = state.current_step_num
    _plan = state.plan

    if _step_num >= len(_plan):
        return Command(goto="formatter", update={"completed": True})

    _current_step = _plan[_step_num]
    _step_count = state.step_count + 1

    _response = model_w_tools.invoke(
        f"Execute the step: {_current_step}.\n"
        + (f"Previous results: {state.results}" if state.results else "")
    )
    _messages = [_response]

    if _response.tool_calls:
        if get_stop_reason([*state.messages, _response], _step_count, state.started_at):
            return Command(
                goto="stop",
                update={"messages": _messages, "step_count": _step_count}
            )
        _tool_messages = tool_node.invoke({"messages": [_response]})["messages"]
        _messages += _tool_messages
        _result = "\n".join(f"{m.name}: {m.content}" for m in _tool_messages)
    else:
        _result = _response.text

    return Command(
        goto="replanner",
        update={
            "step_count": _step_count,
            "current_step_num": _step_num + 1,
            "results": [*state.results, f"step {_step_num+1}: {_result}"],
            "messages": [*_messages, AIMessage(content=f"Completed step {_step_num+1}: {_result}")]
        }
    )

### ----------------------------- ### REPLANER NODE
def replanner_node(state: PlanExecState) -> Command[Literal["executor", "formatter"]]:
    _step_num = state.current_step_num
    _plan = state.plan
    _results = state.results

    if _step_num >= len(_plan):
        return Command(goto="formatter", update={"completed": True})

    _remaining = _plan[_step_num:]
    _response = replanner.invoke(
        f"Task: {state.messages[0].content}\n"
        f"Evaluate the execution progress:\n"
        f"Plan: {_plan}\n"
        f"Completed steps: {_step_num}/{len(_plan)}\n"
        f"Completed steps results: {_results}\n"
        f"Remaining steps: {_remaining}\n"
        f"Decide: continue (next step), replan (adjust the plan), finish (all done and can finish)?\n"
        f"If replan, updated_steps must contain only the steps still to be done."
    )

    if _response.action == "finish":
        return Command(
            goto="formatter",
            update={
                "completed": True,
                "messages": [AIMessage(content=f"Completed: {_response.reasoning}")]
            }
        )
    elif _response.action == "replan" and _response.updated_steps:
        return Command(
            goto="executor",
            update={
                "plan": _response.updated_steps,
                "current_step_num": 0
            }
        )
    return Command(goto="executor")
