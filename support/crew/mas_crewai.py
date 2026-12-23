"""
CrewAI version: triage is the manager of a hierarchical crew and delegates to three specialists.

Run from the project root: uv run --project support/crew python -m support.crew.mas_crewai ["question"]
"""
import json
import os
import sys
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import BaseTool
from crewai_tools import MCPServerAdapter
from dotenv import load_dotenv
from langsmith import Client, trace, tracing_context
from langsmith.wrappers import wrap_anthropic
from mcp import StdioServerParameters

from support.hitl import ask_operator
from support.crew.guard import guarded_call
from support.guardrails import TOOL_PERMISSIONS, check_input, redact_pii
from support.prompts import blocked_answer, system_prompt
from support.observability import tracing_client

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


class GuardedTool(BaseTool):
    """
    The only way an agent can reach an MCP tool: every call goes through guarded_call.
    """
    agent_name: str
    call: Callable[[str, str, dict], str]

    def _run(self, **kwargs) -> str:
        with trace(self.name, run_type="tool", inputs=kwargs) as span:
            _result = self.call(self.agent_name, self.name, kwargs)
            span.end(outputs={"output": _result})
            return _result


class TracedAgent(Agent):
    """
    Adds one span per agent, so the trace shows who called which model and tool.
    """
    def execute_task(self, task, context=None, tools=None):
        with trace(self.role, run_type="chain", inputs={"task": task.description, "context": context}) as span:
            _result = super().execute_task(task, context, tools)
            span.end(outputs={"output": str(_result)})
            return _result


def build_llm() -> LLM:
    """
    CrewAI has no public way to pass an Anthropic client, so tracing wraps its private one.
    """
    llm = LLM(model=MODEL, max_tokens=10_000, timeout=60)
    llm._client = wrap_anthropic(llm._get_sync_client())
    return llm


def build_agent(name: str, tools: list[BaseTool], rules: str = "") -> Agent:
    """
    The role is the plain agent name, because delegation finds a coworker by the exact role.
    The tool cache is off: a cached order status would hide a refund made after it.
    """
    return TracedAgent(
        role=name,
        goal="Solve the customer's request using facts from the tools.",
        backstory=f"{system_prompt(name)}\n\n{rules}".strip(),
        tools=tools,
        llm=build_llm(),
        allow_delegation=False,
        cache=False,
        max_iter=12,
    )


def build_crew(tools: list[BaseTool], call: Callable[[str, str, dict], str]) -> Crew:
    """
    CrewAI does not let a manager have tools, so triage only delegates, like the supervisor in the LangGraph version.
    """
    _agents = [
        build_agent(name, [
            GuardedTool(name=tool.name, description=tool.description, args_schema=tool.args_schema, agent_name=name, call=call)
            for tool in tools if tool.name in TOOL_PERMISSIONS[name]
        ])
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


class CrewSupport:
    def __init__(self, tools: list[BaseTool], client: Client | None = None):
        self.tools = {tool.name: tool for tool in tools}
        self.client = client

    def ask(
        self,
        query: str,
        history: list[tuple[str, str]],
        decide: Callable[[dict], dict] = ask_operator,
        thread_id: str | None = None,
    ) -> dict:
        """
        Handle one customer message in one trace. The result has the same main fields as in the LangGraph version.
        """
        _metadata = {"thread_id": thread_id} if thread_id else {}
        with (
            tracing_context(enabled=self.client is not None, client=self.client, metadata=_metadata),
            trace("support_crewai", run_type="chain", inputs={"query": query}) as span,
        ):
            _result = self._answer(query, history, decide)
            span.end(outputs=_result)
            return _result

    def _answer(self, query: str, history: list[tuple[str, str]], decide: Callable[[dict], dict]) -> dict:
        """
        A crew keeps no conversation between runs, so earlier questions and answers are passed as text.
        """
        _matches = check_input(query)
        if _matches:
            return {"answer": blocked_answer(_matches), "route": [], "tool_log": [], "usage": {}, "blocked": _matches}

        tool_log: list[dict] = []

        def call(agent: str, tool: str, args: dict) -> str:
            _result = guarded_call(agent, tool, args, lambda name, values: self.tools[name].run(**values), decide)
            tool_log.append({"agent": agent, "tool": tool, "args": args, "status": json.loads(_result)["status"], "result": _result})
            return _result

        _history = "\n".join(f"Customer: {question}\nSupport: {answer}" for question, answer in history)
        _crew = build_crew(list(self.tools.values()), call)
        _output = _crew.kickoff(inputs={"query": query, "history": _history or "(this is the first message)"})
        _used = {name.casefold() for name in _crew.tasks[0].processed_by_agents}
        return {
            "answer": redact_pii(_output.raw),
            "route": ["triage", *(name for name in SPECIALISTS if name in _used)],
            "tool_log": tool_log,
            "usage": {
                "llm_calls": _output.token_usage.successful_requests,
                "input_tokens": _output.token_usage.prompt_tokens,
                "output_tokens": _output.token_usage.completion_tokens,
                "cache_read_tokens": _output.token_usage.cached_prompt_tokens,
                "cache_write_tokens": _output.token_usage.cache_creation_tokens,
            },
            "blocked": [],
        }


@contextmanager
def open_crew():
    client = tracing_client()
    with MCPServerAdapter(server_params()) as tools:
        try:
            yield CrewSupport(list(tools), client)
        finally:
            if client:
                client.flush()


def main() -> None:
    history: list[tuple[str, str]] = []
    thread_id = str(uuid.uuid4())
    question = " ".join(sys.argv[1:])
    with open_crew() as app:
        while True:
            query = question or input("\nCustomer (empty line to exit): ").strip()
            if not query:
                break
            result = app.ask(query, history, thread_id=thread_id)
            print(f"\n{result['answer']}\n")
            print(f"[route: {', '.join(result['route']) or 'blocked: ' + ', '.join(result['blocked'])}; "
                  f"tools: {json.dumps([record['tool'] for record in result['tool_log']])}; usage: {result['usage']}]")
            if question:
                break
            if not result["blocked"]:
                history.append((query, result["answer"]))


if __name__ == "__main__":
    main()
