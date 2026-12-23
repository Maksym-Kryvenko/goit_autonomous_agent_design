"""
Trajectory of a run: one entry per node, with the agent that did it. Extended from travel_planner/logger.py.

Entries are kept in the graph state and written to the file when the run ends. So they survive a crash, and a node that
runs again after an approval is logged once. Nodes that only run a subgraph are not logged: the nodes inside them are.
"""
import dataclasses
import functools
import json
import logging
import os
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AnyMessage
from langgraph.types import Command

from support.guardrails import redact_pii

TRAJECTORY_PATH = Path(__file__).resolve().parents[1] / "results" / "trajectory.json"
MAX_TEXT = 500


def masked(value):
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, list):
        return [masked(item) for item in value]
    if isinstance(value, dict):
        return {key: masked(item) for key, item in value.items()}
    return value


def short(text: str) -> str:
    """
    Redact first: a cut email or phone number would not be recognised.
    """
    return redact_pii(text)[:MAX_TEXT]


def message_text(message: AnyMessage) -> str:
    return message.text or json.dumps([{"name": call["name"], "args": call["args"]} for call in getattr(message, "tool_calls", [])], ensure_ascii=False)


def describe(update: dict) -> tuple[str, str]:
    """
    What the node did and its result, taken from its state update.
    """
    _messages = update.get("messages", [])
    if update.get("blocked"):
        return "block", ", ".join(update["blocked"])
    if update.get("stop_reason"):
        return "stop", update["stop_reason"]
    if update.get("handoff"):
        return "handoff", f"{update['handoff']['to']}: {update['handoff']['note']}"
    if update.get("answer"):
        return "answer", update["answer"]
    if update.get("route_reason"):
        return "route", f"{update['current_agent']}: {update['route_reason']}"
    if any(m.type == "tool" for m in _messages):
        return "tool_result", "\n".join(m.text for m in _messages)
    if any(getattr(m, "tool_calls", []) for m in _messages):
        return "tool_call", "\n".join(message_text(m) for m in _messages)
    if _messages:
        return "decide", message_text(_messages[-1])
    return "pass", ""


def used_tools(update: dict) -> list[dict]:
    _messages = update.get("messages", [])
    _calls = [{"name": call["name"], "args": masked(call["args"])} for m in _messages for call in getattr(m, "tool_calls", [])]
    return _calls + [{"name": m.name, "status": m.status} for m in _messages if m.type == "tool"]


def traced(agent: str, name: str, node: Callable) -> Callable:
    """
    Wrap a node so that it adds one entry to state.trajectory. An interrupted node adds nothing until it is finished.
    """
    @functools.wraps(node)
    async def wrapper(state):
        _start = time.monotonic()
        _result = await node(state)
        _update = (_result.update if isinstance(_result, Command) else _result) or {}
        _action, _output = describe(_update)
        _entry = {
            "agent_name": agent,
            "node": name,
            "action": _action,
            "input": short(state.answer or message_text(state.messages[-1])),
            "output": short(_output),
            "tools": used_tools(_update),
            "duration_ms": int((time.monotonic() - _start) * 1000),
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }
        _update = {**_update, "trajectory": [*state.trajectory, _entry]}
        return dataclasses.replace(_result, update=_update) if isinstance(_result, Command) else _update
    return wrapper


class TrajectoryLogger:
    def __init__(self, path: Path | str = TRAJECTORY_PATH):
        self.path = Path(path)

    def save(self, run_id: str, thread_id: str, entries: list[dict]) -> None:
        """
        Add one finished run to the JSON array. A problem with the log must not hide the answer from the customer.
        """
        _temporary = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            _saved = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []
            _new = [{"run_id": run_id, "thread_id": thread_id, "step": step, **entry} for step, entry in enumerate(entries, start=1)]
            _temporary.write_text(json.dumps([*_saved, *_new], ensure_ascii=False, indent=2), encoding="utf-8")
            _temporary.replace(self.path)
        except (OSError, ValueError) as error:
            logging.getLogger(__name__).warning("The trajectory was not saved: %s", error)
