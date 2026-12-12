import time
import uuid

from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from logger import TrajectoryLogger
from nodes import (
    agent_node,
    formatter_node,
    stop_node,
    to_continue,
    tools
)
from schemas import AgentState

logger = TrajectoryLogger()

def create_agent():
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
