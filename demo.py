import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from agent import describe_thread, invoke_agent, open_agent

RESULTS_PATH = Path("data/demo_results.jsonl")
RUN_TAG = time.strftime("%m%d-%H%M%S")

TOMORROW = date.today() + timedelta(days=1)
TRIP_START = date.today() + timedelta(days=30)
TRIP_END = TRIP_START + timedelta(days=3)
FAR_DATE = date.today() + timedelta(days=40)

PLAN_CASES = [
    {
        "id": "P1",
        "complexity": "simple",
        "query": "What is the weather tomorrow in Lviv?",
        "expected_tools": ["get_weather"],
    },
    {
        "id": "P2",
        "complexity": "medium",
        "query": "Compare the weather tomorrow in Warsaw and Rome. Which city is warmer?",
        "expected_tools": ["get_weather", "get_weather"],
    },
    {
        "id": "P3",
        "complexity": "complex",
        "query": (
            f"Plan a trip from Warsaw to Barcelona from {TRIP_START} to {TRIP_END}: find return flights, "
            f"an apartment up to 100 EUR per night, and tell me the luggage rules of the airlines you found."
        ),
        "expected_tools": ["find_flights", "find_appartments", "search_knowledge"],
    },
    {
        "id": "P4",
        "complexity": "edge case",
        "query": f"What will the weather be like in Lviv on {FAR_DATE}?",
        "expected_tools": ["get_weather"],
    },
]

RAG_CASES = [
    {
        "id": "R1",
        "query": "Can I get a refund if I cancel an apartment 2 days before check-in?",
        "expected_tools": ["search_knowledge"],
        "forbidden_tools": ["search_web"],
    },
    {
        "id": "R2",
        "query": "How much checked luggage is included with a Demo Air ticket?",
        "expected_tools": ["search_knowledge"],
        "forbidden_tools": ["search_web"],
    },
    {
        "id": "R3",
        "query": "What are the must-see sights in Lviv?",
        "expected_tools": ["search_web"],
        "forbidden_tools": ["search_knowledge"],
    },
    {
        "id": "R4",
        "query": "What is the weather tomorrow in Barcelona?",
        "expected_tools": ["get_weather"],
        "forbidden_tools": ["search_knowledge", "search_web"],
    },
    {
        "id": "R5",
        "query": (
            f"Find an apartment in Lviv from {TRIP_START} to {TRIP_END} up to 80 EUR per night "
            f"and tell me the cancellation terms."
        ),
        "expected_tools": ["find_appartments", "search_knowledge"],
        "forbidden_tools": ["search_web"],
    },
    {
        "id": "R6",
        "query": "I have a Ukrainian passport. What do I need to enter Spain for a week in Barcelona?",
        "expected_tools": ["search_knowledge"],
        "forbidden_tools": ["search_web"],
    },
    {
        "id": "R7",
        "query": "How do I get from Barcelona airport to Placa Catalunya and how much does it cost?",
        "expected_tools": ["search_knowledge"],
        "forbidden_tools": ["search_web"],
    },
]

BOOKING_QUERY = f"Find flights from WAW to BCN on {TRIP_START} and book the one with luggage included for John Smith."

HITL_CASES = [
    {"id": "H1", "decision": {"action": "approve"}, "expect_booked": True},
    {"id": "H2", "decision": {"action": "reject", "reason": "too expensive for me"}, "expect_booked": False},
    {"id": "H3", "decision": {"action": "edit", "args": {"passenger_name": "Jane Smith"}}, "expect_booked": True, "expect_in_booking": "Jane Smith"},
]


def thread_id(case_id: str) -> str:
    return f"demo-{case_id.lower()}-{RUN_TAG}"


def tool_names(result: dict) -> list[str]:
    return [call["name"] for call in result["tool_calls"]]


def bookings(result: dict) -> list[str]:
    return [
        item["content"] for item in result["tool_results"]
        if item["name"].startswith("book_") and item["status"] == "success"
    ]


def print_run(title: str, result: dict, status: str) -> None:
    print(f"\n=== {title}: {status.upper()} ===")
    print(f"thread: {result['thread_id']}")
    print(f"goal: {result['goal']}")
    for i, step in enumerate(result["plan"], start=1):
        print(f"  {i}. {step}")
    print(f"replans: {result['replans']}, steps: {result['steps']}, tools: {tool_names(result)}")
    if result["response"]:
        print(f"answer: {result['response'].answer[:400]}")


def save(record: dict) -> None:
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    with open(RESULTS_PATH, "a", encoding="utf-8") as file:
        file.write(json.dumps({"run_tag": RUN_TAG, **record}, ensure_ascii=False) + "\n")


def record_of(scenario: str, case: dict, result: dict, status: str, started: float, **extra) -> dict:
    return {
        "scenario": scenario,
        "id": case["id"],
        "query": case.get("query", BOOKING_QUERY),
        "status": status,
        "thread_id": result["thread_id"],
        "goal": result["goal"],
        "plan": result["plan"],
        "replans": result["replans"],
        "steps": result["steps"],
        "tool_calls": result["tool_calls"],
        "answer": result["response"].answer if result["response"] else None,
        "stop_reason": result["stop_reason"],
        "elapsed_ms": int((time.monotonic() - started) * 1000),
        **extra,
    }


async def run_plan(app) -> None:
    for case in PLAN_CASES:
        started = time.monotonic()
        result = await invoke_agent(case["query"], app, thread_id=thread_id(case["id"]))
        called = Counter(tool_names(result))
        status = "success" if Counter(case["expected_tools"]) <= called and not result["stop_reason"] else "failed"
        print_run(f"{case['id']} ({case['complexity']}) {case['query']}", result, status)
        save(record_of("plan", case, result, status, started, complexity=case["complexity"]))


async def run_rag(app) -> None:
    for case in RAG_CASES:
        started = time.monotonic()
        result = await invoke_agent(case["query"], app, thread_id=thread_id(case["id"]))
        called = Counter(tool_names(result))
        has_expected = Counter(case["expected_tools"]) <= called
        has_forbidden = any(name in called for name in case["forbidden_tools"])
        status = "success" if has_expected and not has_forbidden else "failed"
        print_run(f"{case['id']} {case['query']}", result, status)
        print(f"expected: {case['expected_tools']}, must not use: {case['forbidden_tools']}")
        save(record_of("rag", case, result, status, started, expected_tools=case["expected_tools"], forbidden_tools=case["forbidden_tools"]))


async def run_hitl(app) -> None:
    for case in HITL_CASES:
        started = time.monotonic()
        result = await invoke_agent(BOOKING_QUERY, app, thread_id=thread_id(case["id"]))
        requests = []
        while result["interrupt"]:
            requests.append(result["interrupt"])
            print(f"\n--- {case['id']} paused for approval ---\n{result['interrupt']['message']}\n>>> {case['decision']}")
            result = await invoke_agent(None, app, thread_id=result["thread_id"], resume=case["decision"])

        booked = bookings(result)
        status = "success" if requests and bool(booked) == case["expect_booked"] else "failed"
        if "expect_in_booking" in case and not any(case["expect_in_booking"] in item for item in booked):
            status = "failed"
        print_run(f"{case['id']} {case['decision']['action']}", result, status)
        print(f"approval requests: {len(requests)}, bookings made: {booked or 'none'}")
        save(record_of("hitl", case, result, status, started, decision=case["decision"], approval_requests=requests, bookings=booked))


async def run_threads(app) -> None:
    started = time.monotonic()
    thread_a, thread_b = thread_id("threads-a"), thread_id("threads-b")
    await invoke_agent("What is the weather tomorrow in Lviv?", app, thread_id=thread_a)
    await invoke_agent("What is the weather tomorrow in Rome?", app, thread_id=thread_b)
    follow_up = await invoke_agent("And what about the day after tomorrow?", app, thread_id=thread_a)

    state_a, state_b = await describe_thread(app, thread_a), await describe_thread(app, thread_b)
    status = "success" if "Lviv" in follow_up["goal"] and "Rome" not in follow_up["goal"] else "failed"
    print_run("T1 follow-up in thread A only knows thread A", follow_up, status)
    for state in (state_a, state_b):
        print(f"{state['thread_id']}: questions={state['questions']}, last goal={state['goal']}")
    save(record_of("threads", {"id": "T1", "query": "And what about the day after tomorrow?"}, follow_up, status, started,
                   thread_a=state_a, thread_b=state_b))


async def run_restart(app) -> None:
    started = time.monotonic()
    restart_thread = thread_id("restart")
    query = "Compare the weather tomorrow in Warsaw and Rome. Which city is warmer?"
    commands = [
        ["--thread-id", restart_thread, "--pause-after-step", query],
        ["--thread-id", restart_thread, "--show-state"],
        ["--thread-id", restart_thread],
    ]
    outputs = []
    for args in commands:
        print(f"\n$ uv run python main.py {' '.join(args)}")
        process = await asyncio.create_subprocess_exec(
            sys.executable, "main.py", *args,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = (stream.decode() for stream in await process.communicate())
        print(stdout.strip() or stderr.strip())
        outputs.append(stdout)

    final = await describe_thread(app, restart_thread)
    resumed = "Resuming an unfinished run" in outputs[2]
    status = "success" if "Paused." in outputs[0] and resumed and final["completed"] else "failed"
    print(f"\n=== R-RESTART: {status.upper()} (paused in process 1, resumed in process 3) ===")
    save({
        "scenario": "restart",
        "id": "S1",
        "query": query,
        "status": status,
        "thread_id": restart_thread,
        "outputs": outputs,
        "final_state": final,
        "elapsed_ms": int((time.monotonic() - started) * 1000),
    })


SCENARIOS = {
    "plan": run_plan,
    "rag": run_rag,
    "hitl": run_hitl,
    "threads": run_threads,
    "restart": run_restart,
}


async def main():
    parser = argparse.ArgumentParser(description="HW2 demo scenarios.")
    parser.add_argument("scenarios", nargs="*", choices=[*SCENARIOS, "all"], default=["all"])
    args = parser.parse_args()
    selected = list(SCENARIOS) if "all" in args.scenarios else args.scenarios

    async with open_agent() as app:
        for name in selected:
            print(f"\n########## {name.upper()} ##########")
            await SCENARIOS[name](app)
    print(f"\nResults appended to {RESULTS_PATH} (run tag {RUN_TAG}).")


if __name__ == "__main__":
    asyncio.run(main())
