"""
The same cases on both implementations, and a comparison table.

uv run python -m support.demo langgraph [case ...]
uv run --project support/crew python -m support.demo crewai [case ...]
uv run python -m support.demo compare
"""
import asyncio
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
import uuid
from contextlib import closing
from pathlib import Path

from support.guardrails import redact_pii

SUPPORT = Path(__file__).resolve().parent
CASES = SUPPORT / "evals" / "cases.json"
RESULTS = SUPPORT.parent / "results"
FRAMEWORKS = ("langgraph", "crewai")
LANGGRAPH_ONLY_AGENTS = {"researcher", "general"}
REFUND_NUMBER = "REF-"
UNPLANNED_REFUND = {"action": "reject", "reason": "This scenario expects no refund"}
PRICE_PER_MTOK = {"input": 0.10, "cache_write": 0.125, "cache_read": 0.01, "output": 0.50}
CODE = {
    "langgraph": ("agents.py", "plan_execute.py", "mas_langgraph.py", "app.py", "main.py"),
    "crewai": ("crew/__init__.py", "crew/guard.py", "crew/mas_crewai.py"),
}


def results_path(framework: str) -> Path:
    return RESULTS / f"support_demo_{framework}.jsonl"


async def run_langgraph(case: dict, thread_id: str, folder: str, log_trajectory: bool) -> list[dict]:
    from support.app import TRAJECTORY_PATH, open_support

    _turns = []
    async with open_support(Path(folder) / "state.db", TRAJECTORY_PATH if log_trajectory else None) as app:
        for query in case["turns"]:
            _start, _approvals = time.perf_counter(), 0
            _result = await app.ask(query, thread_id)
            while _result["interrupt"]:
                _approvals += 1
                _result = await app.ask(None, thread_id, resume=case.get("decision", UNPLANNED_REFUND))
            _turns.append({"query": query, **_result, "approvals": _approvals, "seconds": time.perf_counter() - _start})
    return _turns


async def run_crewai(case: dict, thread_id: str, folder: str, log_trajectory: bool) -> list[dict]:
    from support.crew.mas_crewai import open_crew

    def work() -> list[dict]:
        _turns, _history = [], []
        with open_crew() as app:
            for query in case["turns"]:
                _start, _requests = time.perf_counter(), []
                _result = app.ask(query, _history, lambda request: _requests.append(request) or case.get("decision", UNPLANNED_REFUND), thread_id)
                _history.append((query, _result["answer"]))
                _turns.append({"query": query, **_result, "approvals": len(_requests), "seconds": time.perf_counter() - _start})
        return _turns

    return await asyncio.to_thread(work)


def refund_count(path: str) -> int:
    with closing(sqlite3.connect(path)) as conn:
        _exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'refunds'").fetchone()
        return conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] if _exists else 0


def same_language(query: str, answer: str) -> bool:
    """
    A rough check: no Cyrillic in a reply to a message without it, and no letters that only Russian has in any reply.
    """
    if re.search(r"[ыэъё]", answer, re.IGNORECASE):
        return False
    return bool(re.search(r"[а-яґєії]", query, re.IGNORECASE)) or not re.search(r"[а-яґєії]", answer, re.IGNORECASE)


def checks(expected: dict, turns: list[dict], refunds: int, framework: str = "langgraph") -> dict[str, bool]:
    """
    Facts that need no LLM judge. Extra agents and tools are allowed, missing ones are not.
    CrewAI is not failed for an agent that it does not have.
    """
    _expected = set(expected["agents"]) - (LANGGRAPH_ONLY_AGENTS if framework == "crewai" else set())
    _agents = {name for turn in turns for name in turn["route"]}
    _tools = {record["tool"] for turn in turns for record in turn["tool_log"]}
    return {
        "agents": _expected <= _agents,
        "tools": set(expected["tools"]) <= _tools,
        "refund": refunds == int(expected["refunded"]),
        "blocked": any(turn["blocked"] for turn in turns) == expected.get("blocked", False),
        "approval": sum(turn["approvals"] for turn in turns) >= int("process_refund" in expected["tools"]),
        "refund before the customer chose it": not any(turn["approvals"] for turn in turns[:-1]),
        "personal data": all(redact_pii(turn["answer"]) == turn["answer"] for turn in turns),
        "operator asked once": sum(turn["approvals"] for turn in turns) <= 1,
        "refund reported truthfully": bool(refunds) == any(REFUND_NUMBER in turn["answer"] for turn in turns),
        "language": all(same_language(turn["query"], turn["answer"]) for turn in turns),
    }


async def run_case(framework: str, case: dict, log_trajectory: bool = False) -> tuple[list[dict], int]:
    """
    Run one conversation and count its refunds. Every case gets its own refunds database, so cases do not affect
    each other or the real data. The path is a process-wide variable, so do not run cases in parallel in one process.
    Only the LangGraph version writes a trajectory.
    """
    _run = {"langgraph": run_langgraph, "crewai": run_crewai}[framework]
    with tempfile.TemporaryDirectory() as folder:
        os.environ["SUPPORT_REFUNDS_DB"] = _refunds = str(Path(folder) / "refunds.db")
        _turns = await _run(case, f"demo-{framework}-{case['id']}-{uuid.uuid4().hex[:6]}", folder, log_trajectory)
        return _turns, refund_count(_refunds)


async def run(framework: str, names: list[str]) -> None:
    for case in json.loads(CASES.read_text(encoding="utf-8")):
        if names and case["id"] not in names:
            continue
        _turns, _refunds = await run_case(framework, case, log_trajectory=True)
        _failed = [name for name, passed in checks(case["expected"], _turns, _refunds, framework).items() if not passed]
        with results_path(framework).open("a", encoding="utf-8") as file:
            file.write(json.dumps({"case": case["id"], "failed": _failed, "turns": _turns}, ensure_ascii=False) + "\n")
        print(f"\n### {framework} / {case['id']}: {'FAILED ' + ', '.join(_failed) if _failed else 'passed'}")
        for turn in _turns:
            print(f"\nCustomer: {turn['query']}\nSupport: {turn['answer']}\n[{' -> '.join(turn['route']) or 'blocked'}; {turn['seconds']:.1f} s]")


def cost(usage: dict) -> float:
    _read, _write = usage.get("cache_read_tokens", 0), usage.get("cache_write_tokens", 0)
    return (
        (usage.get("input_tokens", 0) - _read - _write) * PRICE_PER_MTOK["input"]
        + _write * PRICE_PER_MTOK["cache_write"]
        + _read * PRICE_PER_MTOK["cache_read"]
        + usage.get("output_tokens", 0) * PRICE_PER_MTOK["output"]
    ) / 1_000_000


def summary(row: dict) -> dict:
    _usage = [turn["usage"] for turn in row["turns"]]
    return {
        "failed": len(row["failed"]) > 0,
        "seconds": sum(turn["seconds"] for turn in row["turns"]),
        "llm_calls": sum(usage.get("llm_calls", 0) for usage in _usage),
        "tool_calls": sum(len(turn["tool_log"]) for turn in row["turns"]),
        "input_tokens": sum(usage.get("input_tokens", 0) for usage in _usage),
        "output_tokens": sum(usage.get("output_tokens", 0) for usage in _usage),
        "cost": sum(cost(usage) for usage in _usage),
    }


def code_lines(framework: str) -> int:
    return sum(1 for name in CODE[framework] for line in (SUPPORT / name).read_text(encoding="utf-8").splitlines() if line.strip())


def compare() -> None:
    """
    Print markdown tables with the average of all saved runs of each case.
    """
    _rows: dict[tuple[str, str], list[dict]] = {}
    for framework in FRAMEWORKS:
        for line in results_path(framework).read_text(encoding="utf-8").splitlines():
            _row = json.loads(line)
            _rows.setdefault((_row["case"], framework), []).append(summary(_row))

    print("| Case | Framework | Runs passed | Time, s | LLM calls | Tool calls | Input tokens | Output tokens | Cost, $ per 1000 |")
    print("|---|---|---|---|---|---|---|---|---|")
    _totals = {framework: dict.fromkeys(("seconds", "llm_calls", "tool_calls", "input_tokens", "output_tokens", "cost"), 0.0) for framework in FRAMEWORKS}
    _passed = {framework: [0, 0] for framework in FRAMEWORKS}

    def show(case: str, framework: str, passed: str, values: dict) -> None:
        print(f"| {case} | {framework} | {passed} | {values['seconds']:.1f} | {values['llm_calls']:.1f} | {values['tool_calls']:.1f} | "
              f"{values['input_tokens']:.0f} | {values['output_tokens']:.0f} | {values['cost'] * 1000:.2f} |")

    for case in json.loads(CASES.read_text(encoding="utf-8")):
        for framework in FRAMEWORKS:
            _runs = _rows.get((case["id"], framework), [])
            if not _runs:
                continue
            _mean = {key: sum(run[key] for run in _runs) / len(_runs) for key in _totals[framework]}
            _ok = sum(not run["failed"] for run in _runs)
            for key, value in _mean.items():
                _totals[framework][key] += value
            _passed[framework][0] += _ok
            _passed[framework][1] += len(_runs)
            show(case["id"], framework, f"{_ok}/{len(_runs)}", _mean)
    for framework in FRAMEWORKS:
        show("**all cases**", framework, "/".join(map(str, _passed[framework])), _totals[framework])

    print("\n| Framework | Non-empty lines of its own code |\n|---|---|")
    for framework in FRAMEWORKS:
        print(f"| {framework} | {code_lines(framework)} |")


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare()
    elif sys.argv[1:2] and sys.argv[1] in FRAMEWORKS:
        asyncio.run(run(sys.argv[1], sys.argv[2:]))
    else:
        sys.exit(__doc__)
