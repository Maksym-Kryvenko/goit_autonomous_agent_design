import time
import uuid

from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

from logger import TrajectoryLogger
from nodes import (
    formatter_node,
    stop_node,
    planner_node,
    executor_node,
    replanner_node,
)
from schemas import PlanExecState

logger = TrajectoryLogger()

def create_agent():
    graph = StateGraph(PlanExecState)

    graph.add_node("formatter", logger.wrap("formatter", formatter_node))
    graph.add_node("planner", logger.wrap("planner", planner_node))
    graph.add_node("executor", logger.wrap("executor", executor_node))
    graph.add_node("replanner", logger.wrap("replanner", replanner_node))
    graph.add_node("stop", logger.wrap("stop", stop_node))


    graph.add_edge(START, "planner")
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
