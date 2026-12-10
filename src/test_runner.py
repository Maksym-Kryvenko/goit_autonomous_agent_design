from collections import Counter
import json
from pathlib import Path
import time

from agent import create_agent, invoke_agent

RESULTS_PATH = Path("data/test_results.jsonl")

TEST_CASES = [
    {
        "id": "TC-001",
        "complexity": "simple",
        "query": "What is the weather in Warsaw tomorrow?",
        "expected": "Tomorrow's forecast for Warsaw.",
        "expected_tools": ["get_weather"],
    },
    {
        "id": "TC-002",
        "complexity": "simple",
        "query": "Do Ukrainian citizens need a visa to visit London?",
        "expected": "Current visa requirements based on a web search.",
        "expected_tools": ["search_web"],
    },
    {
        "id": "TC-003",
        "complexity": "medium",
        "query": "Compare the weather in Warsaw and Rome tomorrow. Which city is warmer?",
        "expected": "Forecasts for both cities and which one is warmer.",
        "expected_tools": ["get_weather", "get_weather"],
    },
    {
        "id": "TC-004",
        "complexity": "complex",
        "query": (
            "Plan a trip from Warsaw to Rome, leaving in 5 days and returning 3 days later. "
            "Find flights, an apartment up to 100 EUR per night, "
            "and tell me what to pack based on the weather on the arrival day."
        ),
        "expected": "Round-trip flights, apartments within budget and packing advice based on the forecast.",
        "expected_tools": ["find_flights", "find_appartments", "get_weather"],
    },
]


def run_test_case(test_case: dict, agent_app) -> dict:
    started = time.monotonic()
    try:
        result = invoke_agent(query=test_case["query"], agent_app=agent_app)
    except Exception as error:
        outcome = {
            "run_id": None,
            "actual": f"Error: {error}",
            "status": "error",
            "steps": 0,
            "tool_calls": [],
            "stop_reason": None,
        }
    else:
        called = Counter(call["name"] for call in result["tool_calls"])
        if result["stop_reason"]:
            status = "partial"
        elif Counter(test_case["expected_tools"]) <= called:
            status = "success"
        else:
            status = "failed"

        outcome = {
            "run_id": result["run_id"],
            "actual": result["response"].answer[:500],
            "status": status,
            "steps": result["steps"],
            "tool_calls": result["tool_calls"],
            "stop_reason": result["stop_reason"],
        }

    return {
        "test_id": test_case["id"],
        "complexity": test_case["complexity"],
        "query": test_case["query"],
        "expected": test_case["expected"],
        "expected_tools": test_case["expected_tools"],
        **outcome,
        "elapsed_ms": int((time.monotonic() - started) * 1000),
    }


def main():
    agent_app = create_agent()
    RESULTS_PATH.parent.mkdir(exist_ok=True)

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        for test_case in TEST_CASES:
            record = run_test_case(test_case, agent_app)
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            tools = ", ".join(call["name"] for call in record["tool_calls"]) or "none"
            print(
                f"{record['test_id']} {record['status']}: "
                f"{record['steps']} steps, {record['elapsed_ms']} ms, tools: {tools}"
            )


if __name__ == "__main__":
    main()
