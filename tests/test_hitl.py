import asyncio
import json
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import ValidationError

from logger import TrajectoryLogger
from nodes import human_approval_node
from schemas import BookAppartmentRequest, BookFlightRequest, PlanExecState

FLIGHT_ARGS = {
    "passenger_name": "John Smith",
    "origin": "WAW",
    "destination": "BCN",
    "datetime_origin": "2027-01-15T15:10",
    "company": "Demo Air",
    "price": 90.0,
    "currency": "EUR",
}
BOOK_CALL = {"name": "book_flight", "args": FLIGHT_ARGS, "id": "call-book", "type": "tool_call"}
FIND_CALL = {
    "name": "find_flights",
    "args": {"origin": "WAW", "destination": "BCN", "departure_date": "2027-01-15"},
    "id": "call-find",
    "type": "tool_call",
}
CONFIG = {"configurable": {"thread_id": "hitl-test"}}


def build_app(node=human_approval_node):
    graph = StateGraph(PlanExecState)
    graph.add_node("human_approval", node)
    graph.add_node("replanner", lambda state: {})
    graph.add_edge(START, "human_approval")
    graph.add_edge("replanner", END)
    return graph.compile(checkpointer=InMemorySaver())


async def start(tool_calls, app=None):
    app = app or build_app()
    result = await app.ainvoke(
        {
            "run_id": "run",
            "started_at": time.time(),
            "plan": ["Book the flight"],
            "messages": [HumanMessage(content="Book it"), AIMessage(content="", tool_calls=tool_calls)],
        },
        CONFIG,
    )
    return app, result


async def resume(app, decision):
    return await app.ainvoke(Command(resume=decision), CONFIG)


def tool_messages(state):
    return {m.name: m for m in state["messages"] if isinstance(m, ToolMessage)}


async def test_pauses_before_risky_tool_with_details():
    app, result = await start([BOOK_CALL])

    request = result["__interrupt__"][0].value
    assert request["tool"] == "book_flight"
    assert request["args"] == FLIGHT_ARGS
    assert "Demo Air" in request["message"]
    assert (await app.aget_state(CONFIG)).next == ("human_approval",)
    assert not tool_messages(result)


async def test_approve_runs_the_tool():
    app, _ = await start([BOOK_CALL])

    state = await resume(app, {"action": "approve"})

    message = tool_messages(state)["book_flight"].content
    assert message.startswith("Approved by the user. Result: ")
    assert json.loads(message.split("Result: ", 1)[1])["output"]["status"] == "confirmed"
    assert state["current_step_num"] == 1
    assert "confirmed" in state["results"][-1]


async def test_reject_does_not_run_the_tool():
    app, _ = await start([BOOK_CALL])

    state = await resume(app, {"action": "reject", "reason": "too expensive"})

    message = tool_messages(state)["book_flight"]
    assert message.status == "error"
    assert "Rejected by the user: too expensive" in message.content
    assert "booking_id" not in state["results"][-1]


async def test_edit_runs_the_tool_with_changed_args():
    app, _ = await start([BOOK_CALL])

    state = await resume(app, {"action": "edit", "args": {"passenger_name": "Jane Smith"}})

    message = tool_messages(state)["book_flight"].content
    assert "edits made by the user on purpose: {'passenger_name': 'Jane Smith'}" in message
    assert "Jane Smith" in json.loads(message.split("Result: ", 1)[1])["output"]["summary"]
    request = next(m for m in state["messages"] if isinstance(m, AIMessage) and m.tool_calls)
    assert request.tool_calls[0]["args"]["passenger_name"] == "Jane Smith"


@pytest.mark.parametrize(
    "decision, reason",
    [
        ({"action": "edit", "args": {"passenger_name": "John"}}, "edited args are invalid"),
        ("yes", "unclear decision"),
        ({"action": "edit"}, "unclear decision"),
    ],
)
async def test_invalid_decision_is_treated_as_reject(decision, reason):
    app, _ = await start([BOOK_CALL])

    state = await resume(app, decision)

    message = tool_messages(state)["book_flight"]
    assert message.status == "error"
    assert reason in message.content


async def test_only_risky_calls_need_approval():
    app, result = await start([FIND_CALL, BOOK_CALL])

    assert len(result["__interrupt__"]) == 1
    state = await resume(app, {"action": "reject", "reason": "just looking"})

    messages = tool_messages(state)
    assert "flights" in json.loads(messages["find_flights"].content)["output"]
    assert messages["book_flight"].status == "error"


async def test_waiting_for_human_does_not_count_towards_timeout(monkeypatch):
    logger = TrajectoryLogger()
    monkeypatch.setattr(logger, "log_step", lambda **kwargs: None)
    app, _ = await start([BOOK_CALL], app=build_app(logger.wrap("human_approval", human_approval_node)))

    await asyncio.sleep(0.5)
    state = await resume(app, {"action": "approve"})

    assert 0 < state["elapsed_seconds"] < 0.5
    assert state["trajectory_step"] == 1


@pytest.mark.parametrize(
    "model, data",
    [
        (BookFlightRequest, {**FLIGHT_ARGS, "passenger_name": "John"}),
        (BookFlightRequest, {**FLIGHT_ARGS, "passenger_name": "John Sm1th"}),
        (BookFlightRequest, {**FLIGHT_ARGS, "price": 0}),
        (BookFlightRequest, {**FLIGHT_ARGS, "destination": "WAW"}),
        (BookAppartmentRequest, {
            "guest_name": "John Smith", "address": "Market Square 3",
            "date_in": "2027-01-18", "date_out": "2027-01-15", "total_price": 165, "currency": "EUR",
        }),
    ],
)
def test_booking_request_validation(model, data):
    with pytest.raises(ValidationError):
        model(**data)
