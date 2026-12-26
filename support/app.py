"""
Runtime of the LangGraph version: MCP session, checkpointer, masked LangSmith tracing, and one call per customer message.
"""
import os
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.tracers import LangChainTracer
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.prompts import load_mcp_prompt
from langchain_mcp_adapters.resources import load_mcp_resources
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from langsmith import Client

from support.mas_langgraph import build_support_graph
from support.observability import tracing_client
from support.trajectory_logger import TRAJECTORY_PATH, TrajectoryLogger

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "agent_state" / "agent_state.db"
MODEL = "claude-haiku-5-5"
FAQ_RESOURCE = "faq://general"
REPLY_PROMPT = "support_reply"


def server_connection() -> dict:
    """
    The server gets no API keys: only the default safe variables and the path of the refunds database.
    """
    _env = {key: os.environ[key] for key in ("SUPPORT_REFUNDS_DB",) if key in os.environ}
    return {"transport": "stdio", "command": sys.executable, "args": ["-m", "support.mcp_server"], "cwd": str(ROOT), "env": _env}


@asynccontextmanager
async def mcp_session():
    async with MultiServerMCPClient({"support": server_connection()}).session("support") as session:
        yield session


class SupportApp:
    def __init__(self, graph, client: Client | None = None, logger: TrajectoryLogger | None = None):
        self.graph = graph
        self.logger = logger
        self.callbacks = [LangChainTracer(client=client)] if client else []

    async def is_waiting(self, thread_id: str) -> bool:
        return bool((await self.graph.aget_state({"configurable": {"thread_id": thread_id}})).next)

    async def ask(self, query: str | None, thread_id: str, resume: dict | None = None) -> dict:
        """
        Handle one customer message, or resume a thread that waits for the operator's decision.
        """
        _config = {
            "configurable": {"thread_id": thread_id},
            "callbacks": self.callbacks,
            "run_name": "support_langgraph",
            "metadata": {"thread_id": thread_id},
        }
        if (await self.graph.aget_state(_config)).next:
            _input = Command(resume=resume) if resume is not None else None
        elif query:
            _input = {
                "messages": [HumanMessage(content=query)],
                "run_id": str(uuid.uuid4()), "trajectory": [],
                "current_agent": None, "route_reason": None, "completed": False, "route": [], "handoff": None,
                "plan": [], "current_step": 0, "results": [], "rejected": [],
                "step_count": 0, "elapsed_seconds": 0, "stop_reason": None,
                "tool_log": [], "usage": {}, "blocked": [], "answer": None,
            }
        else:
            raise ValueError("A query is required to start a new run.")

        _state = await self.graph.ainvoke(_input, _config)
        _snapshot = await self.graph.aget_state(_config)
        if self.logger and not _snapshot.next:
            self.logger.save(_state["run_id"], thread_id, _state["trajectory"])
        return {
            "answer": None if _snapshot.next else _state["answer"],
            "interrupt": _snapshot.interrupts[0].value if _snapshot.interrupts else None,
            **{key: _state[key] for key in ("route", "plan", "tool_log", "usage", "blocked", "stop_reason")},
        }


@asynccontextmanager
async def open_support(db_path: Path | str = DB_PATH, trajectory_path: Path | str | None = TRAJECTORY_PATH):
    """
    trajectory_path=None turns the trajectory file off.
    """
    client = tracing_client()
    model = ChatAnthropic(model=MODEL, timeout=60, max_retries=3, max_tokens=10_000)
    async with mcp_session() as session, aiosqlite.connect(db_path) as conn:
        _tools = await load_mcp_tools(session)
        _faq_index = (await load_mcp_resources(session, uris=FAQ_RESOURCE))[0].as_string()

        async def reply_prompt(facts: str, tone: str) -> str:
            _messages = await load_mcp_prompt(session, REPLY_PROMPT, arguments={"issue_summary": facts, "tone": tone})
            return _messages[0].text

        _graph = build_support_graph(model, _tools, _faq_index, reply_prompt).compile(checkpointer=AsyncSqliteSaver(conn))
        try:
            yield SupportApp(_graph, client, TrajectoryLogger(trajectory_path) if trajectory_path else None)
        finally:
            if client:
                client.flush()
