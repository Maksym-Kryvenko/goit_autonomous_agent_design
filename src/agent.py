import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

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
DB_PATH = Path(__file__).resolve().parents[1] / "agent_state" / "agent_state.db"
SERDE = JsonPlusSerializer(allowed_msgpack_modules=[("schemas", "AgentResponse")])


@asynccontextmanager
async def open_agent():
    async with aiosqlite.connect(DB_PATH) as conn:
        yield create_agent(AsyncSqliteSaver(conn, serde=SERDE))


def create_agent(checkpointer: BaseCheckpointSaver):
    graph = StateGraph(PlanExecState)

    graph.add_node("planner", logger.wrap("planner", planner_node))
    graph.add_node("executor", logger.wrap("executor", executor_node))
    graph.add_node("human_approval", logger.wrap("human_approval", human_approval_node))
    graph.add_node("replanner", logger.wrap("replanner", replanner_node))
    graph.add_node("stop", logger.wrap("stop", stop_node))


    graph.add_edge(START, "planner")
    graph.add_edge("stop", END)


    app = graph.compile(checkpointer=checkpointer)
    return app

async def invoke_agent(
    query: str | None,
    agent_app,
    thread_id: str | None = None,
    resume: dict | None = None,
    pause_after_step: bool = False,
):
    _thread_id = thread_id if thread_id else str(uuid.uuid4())
    _config = {"configurable": {"thread_id": _thread_id}}

    if (await agent_app.aget_state(_config)).next:
        _input = Command(resume=resume) if resume is not None else None
    else:
        if not query:
            raise ValueError("A query is required to start a new run.")
        _input = {
            "run_id": str(uuid.uuid4()),
            "messages": [HumanMessage(content=query)],
            "started_at": time.time(),
            "elapsed_seconds": 0,
            "completed": False,
            "trajectory_step": 0,
            "step_count": 0,
            "replan_count": 0,
            "results": [],
            "stop_reason": None,
        }

    _res = await agent_app.ainvoke(
        _input,
        config=_config,
        interrupt_after=["executor"] if pause_after_step else None,
    )
    _snapshot = await agent_app.aget_state(_config)

    _last_query = max(i for i, m in enumerate(_res["messages"]) if isinstance(m, HumanMessage))
    _run_messages = _res["messages"][_last_query:]

    return {
        "run_id": _res["run_id"],
        "thread_id": _thread_id,
        "interrupt": _snapshot.interrupts[0].value if _snapshot.interrupts else None,
        "paused": bool(_snapshot.next) and not _snapshot.interrupts,
        "response": None if _snapshot.next else _res["response"],
        "goal": _res["goal"],
        "plan": _res["plan"],
        "results": _res["results"],
        "replans": _res["replan_count"],
        "steps": _res["step_count"],
        "tool_calls": [
            {"name": call["name"], "args": call["args"]}
            for m in _run_messages
            for call in getattr(m, "tool_calls", [])
        ],
        "tool_results": [
            {"name": m.name, "status": m.status, "content": m.content}
            for m in _run_messages
            if isinstance(m, ToolMessage)
        ],
        "stop_reason": _res.get("stop_reason")
    }

async def describe_thread(agent_app, thread_id: str) -> dict:
    _snapshot = await agent_app.aget_state({"configurable": {"thread_id": thread_id}})
    _values = _snapshot.values
    return {
        "thread_id": thread_id,
        "exists": bool(_values),
        "next": list(_snapshot.next),
        "waiting_for_approval": bool(_snapshot.interrupts),
        "goal": _values.get("goal"),
        "plan": _values.get("plan", []),
        "current_step_num": _values.get("current_step_num", 0),
        "results": _values.get("results", []),
        "questions": [m.content for m in _values.get("messages", []) if isinstance(m, HumanMessage)],
        "completed": _values.get("completed", False),
    }
