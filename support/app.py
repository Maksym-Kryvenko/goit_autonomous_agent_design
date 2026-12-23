"""
Runtime of the LangGraph version: MCP session, checkpointer, masked LangSmith tracing, and one call per customer message.
"""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.tracers import LangChainTracer
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from langsmith import Client

from support.mas_langgraph import build_support_graph
from support.observability import tracing_client

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "agent_state" / "agent_state.db"
MODEL = "claude-haiku-5-5"


def server_connection() -> dict:
    """
    The server gets no API keys: only the default safe variables and the path of the refunds database.
    """
    _env = {key: os.environ[key] for key in ("SUPPORT_REFUNDS_DB",) if key in os.environ}
    return {"transport": "stdio", "command": sys.executable, "args": ["-m", "support.mcp_server"], "cwd": str(ROOT), "env": _env}


@asynccontextmanager
async def mcp_tools():
    async with MultiServerMCPClient({"support": server_connection()}).session("support") as session:
        yield await load_mcp_tools(session)


class SupportApp:
    def __init__(self, graph, client: Client | None = None):
        self.graph = graph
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
                "route": [], "handoff": None, "step_count": 0, "elapsed_seconds": 0, "stop_reason": None,
                "tool_log": [], "usage": {}, "blocked": [], "answer": None,
            }
        else:
            raise ValueError("A query is required to start a new run.")

        _state = await self.graph.ainvoke(_input, _config)
        _snapshot = await self.graph.aget_state(_config)
        return {
            "answer": None if _snapshot.next else _state["answer"],
            "interrupt": _snapshot.interrupts[0].value if _snapshot.interrupts else None,
            **{key: _state[key] for key in ("route", "tool_log", "usage", "blocked", "stop_reason")},
        }


@asynccontextmanager
async def open_support(db_path: Path | str = DB_PATH):
    client = tracing_client()
    model = ChatAnthropic(model=MODEL, timeout=60, max_retries=3, max_tokens=10_000)
    async with mcp_tools() as tools, aiosqlite.connect(db_path) as conn:
        try:
            yield SupportApp(build_support_graph(model, tools).compile(checkpointer=AsyncSqliteSaver(conn)), client)
        finally:
            if client:
                client.flush()
