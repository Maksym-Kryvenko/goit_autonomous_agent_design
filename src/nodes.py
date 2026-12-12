from datetime import date
from typing import Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from safety import get_stop_reason
from tools import (
    search_web,
    get_weather,
    find_appartments,
    find_flights
)
from schemas import AgentResponse, AgentState

load_dotenv()

### -------------------------------------- ### LLM ### -------------------------------------- ###
model = ChatAnthropic(model="claude-haiku-5-5", timeout=30, max_retries=3, max_tokens=10_000)

tools = [search_web, get_weather, find_appartments, find_flights]
model_w_tools = model.bind_tools(tools)
formatter = model.with_structured_output(AgentResponse)

### ---------------------------------- ### AGENT NODE ### ---------------------------------- ###
def agent_node(state: AgentState) -> dict:
    system = SystemMessage(content=f"You are a travel assistant. Today is {date.today()}.")
    response = model_w_tools.invoke([system, *state.messages])
    return {
        "messages": [response],
        "step_count": state.step_count + 1
    }

### ---------------------------------- ### ROUTER NODE ### ---------------------------------- ###
def to_continue(state: AgentState) -> Literal["tools", "formatter", "stop"]:
    if not state.messages[-1].tool_calls:
        return "formatter"

    if get_stop_reason(state.messages, state.step_count, state.started_at):
        return "stop"
    return "tools"

### ---------------------------- ### OUTPUT FORMATTER NODE ### ------------------------------- ###
def formatter_node(state: AgentState) -> dict:
    request = HumanMessage(content="Return your final answer in the required structure.")
    return {"response": formatter.invoke([*state.messages, request])}

### ---------------------------------- ### STOP NODE ### ---------------------------------- ###
def stop_node(state: AgentState) -> dict:
    reason = get_stop_reason(state.messages, state.step_count, state.started_at)
    observations = [m for m in state.messages if isinstance(m, ToolMessage)]
    answer = f"Stopped after {state.step_count} steps: {reason}."
    if observations:
        answer += "\nPartial results:\n" + "\n".join(f"- {m.name}: {m.content[:300]}" for m in observations)
    sources = sorted({m.name for m in observations})
    return {"stop_reason": reason, "response": AgentResponse(answer=answer, confidence=0, sources=sources)}
