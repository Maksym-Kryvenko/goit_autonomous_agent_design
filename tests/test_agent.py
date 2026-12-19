from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

import nodes
import react
import safety
from agent import SERDE, create_agent, invoke_agent
from fakes import ScriptedModel, calls_tools, find_flights_call, tool_call
from schemas import Plan, RePlan

CONTINUE = RePlan(action="continue", reasoning="Next step.")
FINISH = RePlan(action="finish", reasoning="Done.", final_answer="All done.", confidence=0.9, sources=["find_flights"])
BOOK_CALL_ARGS = {
    "passenger_name": "John Smith",
    "origin": "WAW",
    "destination": "BCN",
    "datetime_origin": "2027-01-15T15:10",
    "company": "Demo Air",
    "price": 90.0,
    "currency": "EUR",
}


def build(monkeypatch, steps, react_responses, replans, possible=True):
    monkeypatch.setattr(nodes, "planner", ScriptedModel([Plan(steps=steps, goal="Trip to Barcelona", possible=possible)]))
    monkeypatch.setattr(nodes, "replanner", ScriptedModel(replans))
    llm = ScriptedModel(react_responses)
    monkeypatch.setattr(react, "model_w_tools", llm)
    return create_agent(InMemorySaver(serde=SERDE)), llm


async def test_each_plan_step_runs_as_react_loop(monkeypatch):
    app, llm = build(
        monkeypatch,
        steps=["Find flights", "Pick the cheapest one"],
        react_responses=[
            calls_tools(find_flights_call()),
            AIMessage(content="Flights: Mock Airlines 45 EUR, Demo Air 90 EUR."),
            AIMessage(content="The cheapest is Mock Airlines."),
        ],
        replans=[CONTINUE, FINISH],
    )

    result = await invoke_agent("Find the cheapest flight to Barcelona", app, thread_id="plan")

    assert result["response"].answer == "All done."
    assert result["steps"] == 2
    assert result["results"] == [
        "step 1: Flights: Mock Airlines 45 EUR, Demo Air 90 EUR.",
        "step 2: The cheapest is Mock Airlines.",
    ]
    assert [call["name"] for call in result["tool_calls"]] == ["find_flights"]
    second_step_prompt = llm.calls[2][1].content
    assert "Pick the cheapest one" in second_step_prompt
    assert "Mock Airlines 45 EUR" in second_step_prompt

    state = (await app.aget_state({"configurable": {"thread_id": "plan"}})).values
    assert [m.content for m in state["messages"] if isinstance(m, HumanMessage)] == ["Find the cheapest flight to Barcelona"]
    assert state["trajectory_step"] == 9


async def test_approval_inside_step_pauses_the_plan_and_resumes(monkeypatch):
    app, llm = build(
        monkeypatch,
        steps=["Book the Demo Air flight"],
        react_responses=[calls_tools(tool_call("book_flight", **BOOK_CALL_ARGS)), AIMessage(content="Booked.")],
        replans=[FINISH],
    )

    paused = await invoke_agent("Book the flight for John Smith", app, thread_id="hitl")

    assert paused["interrupt"]["tool"] == "book_flight"
    assert paused["response"] is None

    result = await invoke_agent(None, app, thread_id="hitl", resume={"action": "approve"})

    assert result["interrupt"] is None
    assert result["response"].answer == "All done."
    assert len(llm.calls) == 2
    assert "Human decisions on risky actions" in result["results"][0]
    assert '"note":"Approved by the user."' in result["results"][0]


async def test_rejected_action_is_reported_to_replanner(monkeypatch):
    app, _ = build(
        monkeypatch,
        steps=["Book the Demo Air flight"],
        react_responses=[calls_tools(tool_call("book_flight", **BOOK_CALL_ARGS)), AIMessage(content="Not booked.")],
        replans=[FINISH],
    )

    await invoke_agent("Book the flight for John Smith", app, thread_id="reject")
    result = await invoke_agent(None, app, thread_id="reject", resume={"action": "reject", "reason": "too expensive"})

    assert "Rejected by the user: too expensive" in result["results"][0]
    assert not [item for item in result["tool_results"] if item["status"] == "success"]


async def test_replan_limit_stops_the_plan(monkeypatch):
    monkeypatch.setattr(safety, "MAX_REPLANS", 0)
    app, _ = build(
        monkeypatch,
        steps=["Find flights"],
        react_responses=[AIMessage(content="No flights.")],
        replans=[RePlan(action="replan", updated_steps=["Try again"], reasoning="Nothing found.")],
    )

    result = await invoke_agent("Find flights", app, thread_id="limit")

    assert result["stop_reason"] == "the limit of 0 replans was exceeded"
    assert result["response"].answer.startswith("Stopped after 1 plan steps")
    assert "step 1: No flights." in result["response"].answer


async def test_impossible_task_ends_without_execution(monkeypatch):
    app, llm = build(monkeypatch, steps=[], react_responses=[], replans=[], possible=False)

    result = await invoke_agent("Book a hotel on the Moon", app, thread_id="moon")

    assert result["response"].answer.startswith("The task cannot be completed")
    assert result["steps"] == 0
    assert llm.calls == []
