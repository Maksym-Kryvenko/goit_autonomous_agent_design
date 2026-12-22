"""
Step 1: one CrewAI agent (orders) on the shared MCP server.

Run from the project root: uv run --project support/crew python -m support.crew.app "Where is ORD-12345?"
"""
import os
import sys
from pathlib import Path

from crewai import LLM, Agent, Crew, Task
from crewai.tools import BaseTool
from crewai_tools import MCPServerAdapter
from dotenv import load_dotenv
from mcp import StdioServerParameters

from support.guardrails import TOOL_PERMISSIONS
from support.prompts import system_prompt

ROOT = Path(__file__).resolve().parents[2]
MODEL = "anthropic/claude-haiku-5-5"
SERVER_PYTHON = ROOT / ".venv" / "bin" / "python"

load_dotenv(ROOT / ".env")


def server_params() -> StdioServerParameters:
    """
    The server runs in the main environment, because this one has no ChromaDB, which search_faq needs.
    """
    _env = {key: os.environ[key] for key in ("SUPPORT_REFUNDS_DB",) if key in os.environ}
    return StdioServerParameters(command=str(SERVER_PYTHON), args=["-m", "support.mcp_server"], cwd=str(ROOT), env=_env)


def build_agent(name: str, tools: list[BaseTool]) -> Agent:
    """
    The tool cache is off: a cached order status would hide a refund made after it.
    """
    return Agent(
        role=f"{name} support agent",
        goal="Solve the customer's request using facts from the tools.",
        backstory=system_prompt(name),
        tools=[tool for tool in tools if tool.name in TOOL_PERMISSIONS[name]],
        llm=LLM(model=MODEL, max_tokens=10_000, timeout=60),
        allow_delegation=False,
        cache=False,
        max_iter=12,
    )


def ask(query: str):
    with MCPServerAdapter(server_params()) as tools:
        agent = build_agent("orders", list(tools))
        task = Task(
            description="Answer the customer's message:\n{query}",
            expected_output="A reply to the customer in the language of their message.",
            agent=agent,
        )
        return Crew(agents=[agent], tasks=[task], cache=False).kickoff(inputs={"query": query})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('Usage: uv run --project support/crew python -m support.crew.app "question"')
    result = ask(sys.argv[1])
    print(f"\n{result.raw}\n\n[usage: {result.token_usage}]")
