import time
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
import sqlite3

from logger import TrajectoryLogger
from nodes import (
    stop_node,
    planner_node,
    executor_node,
    human_approval_node,
    replanner_node,
)
from schemas import PlanExecState

logger = TrajectoryLogger()
conn = sqlite3.connect(Path(__file__).resolve().parents[1] / "agent_state" / "agent_state.db", check_same_thread=False)
saver = SqliteSaver(
    conn,
    serde=JsonPlusSerializer(allowed_msgpack_modules=[("schemas","AgentResponse")])
    )

def create_agent():
    graph = StateGraph(PlanExecState)

    graph.add_node("planner", logger.wrap("planner", planner_node))
    graph.add_node("executor", logger.wrap("executor", executor_node))
    graph.add_node("human_approval", logger.wrap("human_approval", human_approval_node))
    graph.add_node("replanner", logger.wrap("replanner", replanner_node))
    graph.add_node("stop", logger.wrap("stop", stop_node))


    graph.add_edge(START, "planner")
    graph.add_edge("stop", END)


    app = graph.compile(checkpointer=saver)
    return app

def invoke_agent(query: str, agent_app, thread_id: str | None = None, resume: dict | None = None):
    _thread_id = thread_id if thread_id else str(uuid.uuid4())
    _config = {"configurable": {"thread_id": _thread_id}}
    _state = agent_app.get_state(_config)
    
    if not _state.values:
        _run_id = str(uuid.uuid4())
        _res = agent_app.invoke({
            "run_id": _run_id,
            "messages": [HumanMessage(content=query)],
            "started_at": time.time()
            },
            config=_config
        )
    elif _state.next:
        _res = agent_app.invoke(
            Command(resume=resume) if resume is not None else None,
            config=_config
        )
        _run_id = _res["run_id"]
    else:
        _run_id = str(uuid.uuid4())
        _res = agent_app.invoke({
            "run_id": _run_id,
            "messages": [HumanMessage(content=query)],
            "started_at": time.time(),
            "completed": False,
            "trajectory_step": 0,
            "step_count": 0,
            "results": [],
            "stop_reason": None
            },
            config=_config
        )

    _last_query = max(i for i, m in enumerate(_res["messages"]) if isinstance(m, HumanMessage))
    _run_messages = _res["messages"][_last_query:]

    _interrupts = _res.get("__interrupt__", [])

    return {
        "run_id": _run_id,
        "thread_id": _thread_id,
        "interrupt": _interrupts[0].value if _interrupts else None,
        "response": None if _interrupts else _res["response"],
        "steps": _res["step_count"],
        "tool_calls": [
            {"name": call["name"], "args": call["args"]}
            for m in _run_messages
            for call in getattr(m, "tool_calls", [])
        ],
        "stop_reason": _res.get("stop_reason")
    }
