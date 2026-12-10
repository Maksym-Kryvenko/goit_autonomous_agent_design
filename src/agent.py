from datetime import date
import time
from typing import Annotated, Literal
import uuid

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from logger import TrajectoryLogger
from safety import get_stop_reason
from tools import (
    search_web,
    get_weather,
    find_appartments,
    find_flights
)
from schemas import AgentResponse

load_dotenv()

logger = TrajectoryLogger()

### Agent State
class AgentState(BaseModel):
    run_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int = 0
    started_at: float
    stop_reason: str | None = None
    response: AgentResponse | None = None

def create_agent():
    ### LLM
    model = ChatAnthropic(model="claude-haiku-5-5", timeout=30, max_retries=3, max_tokens=10_000)

    tools = [search_web, get_weather, find_appartments, find_flights]
    model_w_tools = model.bind_tools(tools)
    formatter = model.with_structured_output(AgentResponse)

    ### Agent node
    def agent_node(state: AgentState) -> dict:
        system = SystemMessage(content=f"You are a travel assistant. Today is {date.today()}.")
        response = model_w_tools.invoke([system, *state.messages])
        return {
            "messages": [response],
            "step_count": state.step_count + 1
        }

    ### Router
    def to_continue(state: AgentState) -> Literal["tools", "formatter", "stop"]:
        if not state.messages[-1].tool_calls:
            return "formatter"

        if get_stop_reason(state.messages, state.step_count, state.started_at):
            return "stop"
        return "tools"

    ### Output formatter node
    def formatter_node(state: AgentState) -> dict:
        request = HumanMessage(content="Return your final answer in the required structure.")
        return {"response": formatter.invoke([*state.messages, request])}

    def stop_node(state: AgentState) -> dict:
        reason = get_stop_reason(state.messages, state.step_count, state.started_at)
        observations = [m for m in state.messages if isinstance(m, ToolMessage)]
        answer = f"Stopped after {state.step_count} steps: {reason}."
        if observations:
            answer += "\nPartial results:\n" + "\n".join(f"- {m.name}: {m.content[:300]}" for m in observations)
        sources = sorted({m.name for m in observations})
        return {"stop_reason": reason, "response": AgentResponse(answer=answer, confidence=0, sources=sources)}

    ### Graph
    graph = StateGraph(AgentState)

    graph.add_node("agent", logger.wrap("agent", agent_node))
    graph.add_node("tools", logger.wrap("tools", ToolNode(tools).invoke))
    graph.add_node("formatter", logger.wrap("formatter", formatter_node))
    graph.add_node("stop", logger.wrap("stop", stop_node))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", to_continue)
    graph.add_edge("tools", "agent")
    graph.add_edge("formatter", END)
    graph.add_edge("stop", END)


    app = graph.compile()
    return app

def invoke_agent(query: str, agent_app):
    _run_id = str(uuid.uuid4())
    _res = agent_app.invoke({
        "run_id": _run_id,
        "messages": [HumanMessage(content=query)],
        "started_at": time.monotonic()
    })

    return {
        "run_id": _run_id,
        "response": _res["response"],
        "steps": _res["step_count"],
        "tool_calls": [
            {"name": call["name"], "args": call["args"]}
            for m in _res["messages"]
            for call in getattr(m, "tool_calls", [])
        ],
        "stop_reason": _res.get("stop_reason")
    }
