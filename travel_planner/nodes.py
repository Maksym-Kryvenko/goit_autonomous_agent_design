from typing import Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.graph import END
from langgraph.types import Command

from react import model, react_subgraph, step_result, system_prompt, tools
from safety import get_plan_stop_reason
from schemas import AgentResponse, Plan, RePlan, PlanExecState

planner = model.with_structured_output(Plan).with_retry(stop_after_attempt=3)
replanner = model.with_structured_output(RePlan).with_retry(stop_after_attempt=3)

FINAL_ANSWER = "final_answer"
HISTORY_MAX_TOKENS = 2_000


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
    reason = get_plan_stop_reason(state.step_count, state.replan_count, state.elapsed_seconds)
    answer = f"Stopped after {state.step_count} plan steps: {reason}."
    if state.results:
        answer += "\nPartial results:\n" + "\n".join(f"- {result[:300]}" for result in state.results)
    sources = sorted({m.name for m in state.messages if isinstance(m, ToolMessage)})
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
            "goal": _plan.goal,
            "response": AgentResponse(answer=_answer, confidence=0, sources=[]),
            "messages": [AIMessage(content=_answer, name=FINAL_ANSWER)]
        }
    )

### ----------------------------- ### EXECUTOR NODE
async def executor_node(state: PlanExecState) -> Command[Literal["replanner", "stop"]]:
    _step_num = state.current_step_num
    _plan = state.plan

    if _step_num >= len(_plan):
        return Command(goto="replanner")
    if get_plan_stop_reason(state.step_count, state.replan_count, state.elapsed_seconds):
        return Command(goto="stop")

    _prompt = (
        f"Execute the step: {_plan[_step_num]}\n"
        + (f"Previous results: {state.results}\n" if state.results else "")
        + "You cannot ask the user questions. When the step is done, reply with its result, "
        "keeping every fact later steps may need (numbers, names, prices, dates, links)."
    )
    _result = await react_subgraph.ainvoke({
        "run_id": state.run_id,
        "trajectory_step": state.trajectory_step,
        "messages": [HumanMessage(content=_prompt)],
    })
    return complete_step(
        state,
        [m for m in _result["messages"] if not isinstance(m, HumanMessage)],
        result=step_result(_result),
        step_count=state.step_count + 1,
        trajectory_step=_result["trajectory_step"],
        elapsed_seconds=state.elapsed_seconds + _result["elapsed_seconds"],
    )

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
