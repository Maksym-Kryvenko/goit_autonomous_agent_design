"""
CrewAI version, step 2: triage is the manager of a hierarchical crew and delegates to three specialists.

Run from the project root: uv run --project support/crew python -m support.crew.app ["question"]
"""
import os
import sys
from pathlib import Path

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import BaseTool
from crewai_tools import MCPServerAdapter
from dotenv import load_dotenv
from mcp import StdioServerParameters

from support.guardrails import RISKY_TOOLS, TOOL_PERMISSIONS
from support.prompts import system_prompt

ROOT = Path(__file__).resolve().parents[2]
MODEL = "anthropic/claude-haiku-5-5"
SERVER_PYTHON = ROOT / ".venv" / "bin" / "python"
SPECIALISTS = ("orders", "billing", "tech")

MANAGER_RULES = """You have no tools for orders, payments or the FAQ. To transfer a request, delegate it to one specialist and wait for the reply.
Any specialist can look up the FAQ, so delegate general questions too. A greeting or a question about which order the customer means needs no delegation.
The specialist sees only what you write: pass on the customer's words, the order or payment id and what was said earlier.
Then write the final reply to the customer yourself. Use only facts from the specialist's reply and keep the options it offers. Do not promise anything it did not confirm."""

load_dotenv(ROOT / ".env")


def server_params() -> StdioServerParameters:
    """
    The server runs in the main environment, because this one has no ChromaDB, which search_faq needs.
    """
    _env = {key: os.environ[key] for key in ("SUPPORT_REFUNDS_DB",) if key in os.environ}
    return StdioServerParameters(command=str(SERVER_PYTHON), args=["-m", "support.mcp_server"], cwd=str(ROOT), env=_env)


def build_agent(name: str, tools: list[BaseTool], rules: str = "") -> Agent:
    """
    The role is the plain agent name, because delegation finds a coworker by the exact role.
    The tool cache is off: a cached order status would hide a refund made after it.
    """
    return Agent(
        role=name,
        goal="Solve the customer's request using facts from the tools.",
        backstory=f"{system_prompt(name)}\n\n{rules}".strip(),
        tools=tools,
        llm=LLM(model=MODEL, max_tokens=10_000, timeout=60),
        allow_delegation=False,
        cache=False,
        max_iter=12,
    )


def build_crew(tools: list[BaseTool]) -> Crew:
    """
    CrewAI does not let a manager have tools, so triage has none here, unlike in the LangGraph version.
    Risky tools are left out until the operator approval is added (step 3).
    """
    _agents = [
        build_agent(name, [tool for tool in tools if tool.name in TOOL_PERMISSIONS[name] - RISKY_TOOLS])
        for name in SPECIALISTS
    ]
    _task = Task(
        description="Conversation so far:\n{history}\n\nReply to the customer's new message:\n{query}",
        expected_output="Only the text of the reply to the customer, in the language of the new message.",
    )
    return Crew(
        agents=_agents,
        tasks=[_task],
        process=Process.hierarchical,
        manager_agent=build_agent("triage", [], MANAGER_RULES),
        cache=False,
    )


def ask(tools: list[BaseTool], query: str, history: list[tuple[str, str]]):
    """
    A crew keeps no conversation between runs, so earlier questions and answers are passed as text.
    """
    _history = "\n".join(f"Customer: {question}\nSupport: {answer}" for question, answer in history)
    return build_crew(tools).kickoff(inputs={"query": query, "history": _history or "(this is the first message)"})


def main() -> None:
    history: list[tuple[str, str]] = []
    query = " ".join(sys.argv[1:])
    single = bool(query)
    with MCPServerAdapter(server_params()) as tools:
        while query := query or input("\nCustomer (empty line to exit): ").strip():
            result = ask(list(tools), query, history)
            print(f"\n{result.raw}\n\n[usage: {result.token_usage}]")
            if single:
                return
            history.append((query, result.raw))
            query = ""


if __name__ == "__main__":
    main()
