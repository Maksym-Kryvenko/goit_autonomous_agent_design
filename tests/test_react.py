import itertools
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import react
import safety
from fakes import ScriptedModel, calls_tools, find_flights_call, tool_call
from react import build_react_graph

FLIGHT_ARGS = {
    "passenger_name": "John Smith",
    "origin": "WAW",
    "destination": "BCN",
    "datetime_origin": "2027-01-15T15:10",
    "company": "Demo Air",
    "price": 90.0,
    "currency": "EUR",
}


def use_llm(monkeypatch, responses) -> ScriptedModel:
    llm = ScriptedModel(responses)
    monkeypatch.setattr(react, "model_w_tools", llm)
    return llm


async def run(query="Find flights from Warsaw to Barcelona", app=None, config=None):
    app = app or build_react_graph().compile()
    return await app.ainvoke({"run_id": "test", "messages": [HumanMessage(content=query)]}, config)


def message_types(state) -> list[str]:
    return [type(m).__name__ for m in state["messages"]]


async def test_react_cycle_llm_tool_llm(monkeypatch):
    llm = use_llm(monkeypatch, [calls_tools(find_flights_call()), AIMessage(content="Two flights found.")])

    state = await run()

    assert state["answer"] == "Two flights found."
    assert state["step_count"] == 2
    assert state.get("stop_reason") is None
    assert message_types(state) == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    observation = llm.calls[1][-1]
    assert isinstance(observation, ToolMessage)
    assert json.loads(observation.content)["status"] == "success"


async def test_answer_without_tools(monkeypatch):
    use_llm(monkeypatch, [AIMessage(content="Hello!")])

    state = await run("Hi")

    assert state["answer"] == "Hello!"
    assert state["step_count"] == 1
    assert message_types(state) == ["HumanMessage", "AIMessage"]


async def test_tool_error_goes_back_to_llm(monkeypatch):
    bad_call = tool_call("find_flights", origin="WAW", destination="WAW", departure_date="2027-01-15")
    llm = use_llm(monkeypatch, [calls_tools(bad_call), calls_tools(find_flights_call()), AIMessage(content="Fixed it.")])

    state = await run()

    error = json.loads(llm.calls[1][-1].content)
    assert error["status"] == "error"
    assert error["error"].startswith("Invalid arguments")
    assert state["answer"] == "Fixed it."


async def test_loop_detection_stops_the_agent(monkeypatch):
    use_llm(monkeypatch, (calls_tools(find_flights_call()) for _ in itertools.count()))

    state = await run()

    assert "same tool was called with the same arguments 3 times" in state["stop_reason"]
    assert state["step_count"] == 3
    assert state["answer"].startswith("Stopped after 3 steps")
    executed = [m for m in state["messages"] if isinstance(m, ToolMessage) and m.status == "success"]
    assert len(executed) == 2
    skipped = state["messages"][-2]
    assert skipped.status == "error"
    assert "Not executed" in json.loads(skipped.content)["error"]


async def test_max_steps_stops_the_agent(monkeypatch):
    monkeypatch.setattr(safety, "MAX_STEPS", 3)
    use_llm(monkeypatch, (calls_tools(find_flights_call(f"2027-01-{day:02d}")) for day in itertools.count(10)))

    state = await run()

    assert state["stop_reason"] == "the limit of 3 steps was reached"
    assert state["step_count"] == 3
    assert "Partial results" in state["answer"]


async def test_timeout_stops_the_agent(monkeypatch):
    monkeypatch.setattr(safety, "TIMEOUT_SECONDS", 0)
    use_llm(monkeypatch, [calls_tools(find_flights_call())])

    state = await run()

    assert state["stop_reason"] == "the timeout of 0 seconds was exceeded"
    assert not [m for m in state["messages"] if isinstance(m, ToolMessage) and m.status == "success"]


async def test_risky_call_waits_for_human_approval(monkeypatch):
    use_llm(monkeypatch, [calls_tools(tool_call("book_flight", **FLIGHT_ARGS))])
    app = build_react_graph().compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "risky"}}

    state = await run("Book it", app=app, config=config)

    assert state["__interrupt__"][0].value["tool"] == "book_flight"
    assert (await app.aget_state(config)).next == ("human_approval",)
    assert not [m for m in state["messages"] if isinstance(m, ToolMessage)]


@pytest.mark.parametrize(
    "calls, is_loop",
    [
        (["a", "a", "a"], True),
        (["a", "a", "b", "a"], False),
        (["a", "b", "a", "b", "a"], False),
    ],
)
def test_loop_detector_needs_consecutive_repeats(calls, is_loop):
    detector = safety.LoopDetector()

    results = [detector.check("search_web", {"query": query}) for query in calls]

    assert results[-1] is is_loop


@pytest.mark.parametrize(
    "step_count, replan_count, elapsed, reason",
    [
        (0, 0, 0, None),
        (10, 0, 0, "the limit of 10 plan steps was reached"),
        (1, 4, 0, "the limit of 3 replans was exceeded"),
        (1, 3, 0, None),
        (1, 0, 600, "the plan timeout of 600 seconds was exceeded"),
    ],
)
def test_plan_stop_reason(step_count, replan_count, elapsed, reason):
    assert safety.get_plan_stop_reason(step_count, replan_count, elapsed) == reason
