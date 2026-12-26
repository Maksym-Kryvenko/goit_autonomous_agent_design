"""
Guardrails around every tool call of the CrewAI version. No CrewAI imports, so it is tested without the crew environment.

CrewAI's own before_tool_call hooks are not used: when a hook raises an error, CrewAI ignores it and runs the tool.
"""
import json
from collections.abc import Callable
from threading import Lock

from support.hitl import apply_decision, approval_request, not_needed
from support.guardrails import RISKY_TOOLS, check_tool_call, sanitize_tool_output
from support.schemas import error_json

_one_approval_at_a_time = Lock()


def _approved_call(agent: str, tool: str, args: dict, run: Callable[[str, dict], str], decide: Callable[[dict], dict]) -> str:
    """
    CrewAI can run several tool calls in parallel threads, so the operator gets the questions one by one.
    """
    with _one_approval_at_a_time:
        _order = json.loads(run("check_order_status", {"order_id": args["order_id"]}))
        if _order["status"] == "error":
            return error_json(tool, _order["error"])
        _done = not_needed(_order["data"])
        if _done:
            return error_json(tool, _done)
        try:
            _answer = decide(approval_request(tool, args, _order["data"]))
        except (Exception, KeyboardInterrupt):
            _answer = {"action": "reject", "reason": "the operator is not available"}
        _args, _rejected = apply_decision(agent, tool, args, _answer)
        return error_json(tool, _rejected) if _rejected else run(tool, _args)


def guarded_call(agent: str, tool: str, args: dict, run: Callable[[str, dict], str], decide: Callable[[dict], dict]) -> str:
    """
    Allowlist, argument validation, approval, and cleaning of the result. Any error means that the tool does not run.

    run(tool, args) calls the MCP server; decide(request) returns the operator's decision.
    """
    try:
        _blocked = check_tool_call(agent, tool, args)
        if _blocked:
            return error_json(tool, _blocked)
        _result = _approved_call(agent, tool, args, run, decide) if tool in RISKY_TOOLS else run(tool, args)
        return sanitize_tool_output(_result)
    except Exception as error:
        return error_json(tool, f"The tool failed: {error}")
