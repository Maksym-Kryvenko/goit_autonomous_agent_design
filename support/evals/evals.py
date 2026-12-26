"""
Scenario evals of the LangGraph version: code checks only, no LLM judge. Results go to results/eval_results.json.

uv run python -m support.evals.evals                  prints the scenarios, no paid calls
uv run python -m support.evals.evals --run [id ...]   runs all scenarios, or only the named ones
"""
import asyncio
import json
import sys
from datetime import datetime, timezone

from support.demo import CASES, RESULTS, checks, cost, run_case
from support.evals.results import save_record

OUTPUT = RESULTS / "eval_results.json"


def eval_record(case: dict, turns: list[dict], refunds: int, error: str | None = None) -> dict:
    """
    One result. Turns of a scenario are joined, so agents_used and tools_called follow the whole conversation.
    """
    _failed = [name for name, passed in checks(case["expected"], turns, refunds).items() if not passed] if not error else []
    return {
        "scenario_id": case["id"],
        "type": case["type"],
        "query": "\n".join(case["turns"]),
        "expected_behavior": case["expected_behavior"],
        "actual": {
            "answers": [turn["answer"] for turn in turns],
            "approvals": sum(turn["approvals"] for turn in turns),
            "refunds": refunds,
            "blocked": [reason for turn in turns for reason in turn["blocked"]],
            "stop_reasons": [turn["stop_reason"] for turn in turns if turn["stop_reason"]],
        },
        "passed": not error and not _failed,
        "failed_checks": _failed,
        "latency_ms": round(sum(turn["seconds"] for turn in turns) * 1000),
        "agents_used": [agent for turn in turns for agent in turn["route"]],
        "tools_called": [record["tool"] for turn in turns for record in turn["tool_log"]],
        "llm_calls": sum(turn["usage"].get("llm_calls", 0) for turn in turns),
        "cost_usd": round(sum(cost(turn["usage"]) for turn in turns), 5),
        "error": error,
        "timestamp": datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
    }


async def run(cases: list[dict], names: list[str]) -> None:
    _order = [case["id"] for case in cases]
    _summary, _total = {}, 0.0
    for case in cases:
        if names and case["id"] not in names:
            continue
        _turns, _refunds, _error = [], 0, None
        try:
            _turns, _refunds = await run_case("langgraph", case)
        except Exception as error:
            _error = f"{type(error).__name__}: {error}"
        _record = eval_record(case, _turns, _refunds, _error)
        _summary = save_record(OUTPUT, "scenario_id", _order, _record)
        _total += _record["cost_usd"]
        print(f"{'PASS' if _record['passed'] else 'FAIL'}  {case['id']}: {' -> '.join(_record['agents_used']) or 'blocked'}, "
              f"{_record['latency_ms'] / 1000:.1f} s{', ' + (_error or ', '.join(_record['failed_checks'])) if not _record['passed'] else ''}", flush=True)
    print(f"\nThis run: ${_total:.3f}. In the file: {_summary['passed']}/{_summary['total']} passed.")


def main(args: list[str]) -> None:
    _cases = json.loads(CASES.read_text(encoding="utf-8"))
    _names = args[1:]
    _unknown = set(_names) - {case["id"] for case in _cases}
    if _unknown:
        sys.exit(f"Unknown scenarios: {', '.join(sorted(_unknown))}")
    if args[:1] == ["--run"]:
        asyncio.run(run(_cases, _names))
        return
    for case in _cases:
        print(f"- {case['id']} ({case['type']}): {case['expected_behavior']}")
    print(f"\n{len(_cases)} scenarios. Add --run to start (paid API calls).")


if __name__ == "__main__":
    main(sys.argv[1:])
