import json

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import ValidationError

from fakes import calls_tools, tool_call
from support import agents
from support.mcp_server import TONES
from support.prompts import REFUSED_ANSWER, STOPPED_ANSWER
from support.schemas import MAX_PLAN_STEPS, Plan, RePlan
from support_fakes import decided, planned, refund_call, refund_script, refunded, routed, structured, support, transfer

CHECK_ORDER = calls_tools(tool_call("check_order_status", order_id="ORD-12345"))
CHECK_PAYMENT = calls_tools(tool_call("check_payment", payment_id="PAY-67890"))


@pytest.fixture(autouse=True)
def refunds_db(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_REFUNDS_DB", str(tmp_path / "refunds.db"))


async def test_plan_runs_step_by_step_and_the_replanner_writes_the_answer():
    app, model = support(
        routed("billing"), planned("Check the order", "Process the refund"),
        CHECK_ORDER, AIMessage(content="The order is late"), decided("continue"),
        refund_call(), AIMessage(content="Refund made"), decided("finish", answer="We refunded 1500 UAH"),
    )

    paused = await app.ask("Refund ORD-12345", "t")
    assert (paused["answer"], paused["interrupt"]["tool"]) == (None, "process_refund")
    result = await app.ask(None, "t", resume={"action": "approve"})

    assert result["answer"] == "We refunded 1500 UAH"
    assert result["plan"] == ["Check the order", "Process the refund"]
    assert [(record["agent"], record["tool"]) for record in result["tool_log"]] == [("billing", "check_order_status"), ("billing", "process_refund")]
    assert result["usage"]["llm_calls"] == 4
    assert "Do only this step: Process the refund" in model.calls[5][0].content
    assert "Check the order: The order is late" in model.calls[5][0].content
    assert refunded()


async def test_final_state_has_the_plan_and_the_next_message_clears_it():
    app, _ = support(
        routed("billing"), planned("Check the payment"), CHECK_PAYMENT, AIMessage(content="It is paid"), decided("finish", answer="Paid"),
        routed("general"), AIMessage(content="Bye"),
    )
    config = {"configurable": {"thread_id": "t"}}

    await app.ask("Is PAY-67890 OK?", "t")
    state = (await app.graph.aget_state(config)).values
    assert (state["plan"], state["current_step"], state["results"]) == (["Check the payment"], 1, ["Check the payment: It is paid"])

    await app.ask("Thanks", "t")
    state = (await app.graph.aget_state(config)).values
    assert (state["plan"], state["current_step"], state["results"]) == ([], 0, [])


async def test_planner_can_ask_the_customer():
    app, model = support(routed("billing"), planned(reply="Which order?"))

    result = await app.ask("I want a refund", "t")

    assert (result["answer"], result["plan"], len(model.calls)) == ("Which order?", [], 2)


async def test_replan_keeps_the_done_steps():
    app, model = support(
        routed("billing"), planned("Check the payment", "Wrong step"),
        CHECK_PAYMENT, AIMessage(content="It is paid"), decided("replan", "Check the order"),
        CHECK_ORDER, AIMessage(content="It is late"), decided("finish", answer="Done"),
    )

    result = await app.ask("Is my payment OK?", "t")

    assert (result["answer"], result["plan"]) == ("Done", ["Check the payment", "Check the order"])
    assert "Replans left: 0" in model.calls[-1][0].content


async def test_second_replan_stops_the_run():
    app, _ = support(
        routed("billing"), planned("One"), AIMessage(content="Nothing"), decided("replan", "Two"),
        AIMessage(content="Nothing"), decided("replan", "Three"),
    )

    result = await app.ask("Help", "t")

    assert result["answer"] == STOPPED_ANSWER
    assert "replans" in result["stop_reason"]


async def test_continue_after_the_last_step_stops_the_run():
    app, _ = support(routed("billing"), planned("One"), AIMessage(content="Nothing"), decided("continue"))

    assert "without a final answer" in (await app.ask("Help", "t"))["stop_reason"]


async def test_handoff_inside_a_step_ends_the_plan():
    app, model = support(routed("billing"), planned("Transfer to orders", "Never done"), transfer("orders"), AIMessage(content="It arrives soon"))

    result = await app.ask("Where is ORD-12345?", "t")

    assert (result["route"], result["answer"]) == (["supervisor", "billing", "orders"], "It arrives soon")
    assert "The billing agent of your team has transferred" in model.calls[-1][0].content


async def test_rejected_refund_is_not_offered_to_the_operator_again():
    app, model = support(
        routed("billing"), planned("Process the refund"), refund_call(), AIMessage(content="Rejected"),
        decided("replan", "Try the refund again"),
        calls_tools(tool_call("process_refund", order_id="ORD-12345", reason="Another reason")), AIMessage(content="Still rejected"),
        decided("finish", answer="It was not done"),
    )
    await app.ask("Refund ORD-12345", "t")

    result = await app.ask(None, "t", resume={"action": "reject", "reason": "parcel arrived"})

    assert (result["interrupt"], result["answer"]) == (None, "It was not done")
    assert "parcel arrived" in model.calls[4][0].content
    assert "already rejected" in json.loads(result["tool_log"][-1]["result"])["error"]
    assert not refunded()


async def test_rejected_refund_cannot_come_back_through_another_agent():
    app, _ = support(
        routed("billing"), planned("Process the refund"), refund_call(), transfer("orders"), transfer("billing"), AIMessage(content="It was not done"),
    )
    await app.ask("Refund ORD-12345", "t")

    result = await app.ask(None, "t", resume={"action": "reject"})

    assert (result["interrupt"], result["answer"], result["route"]) == (None, "It was not done", ["supervisor", "billing", "orders"])
    assert not refunded()


async def test_customer_can_ask_for_the_refund_again_later():
    app, _ = support(*refund_script("Not done"), *refund_script())
    await app.ask("Refund ORD-12345", "t")
    await app.ask(None, "t", resume={"action": "reject"})

    assert (await app.ask("The parcel is still not here, refund please", "t"))["interrupt"]
    assert (await app.ask(None, "t", resume={"action": "approve"}))["answer"] == "Done"
    assert refunded()


async def test_approval_inside_a_plan_survives_a_restart_without_repeated_calls(tmp_path):
    script = [
        routed("billing"), planned("Check the order", "Process the refund"), CHECK_ORDER, AIMessage(content="Late"), decided("continue"),
        refund_call(), AIMessage(content="Refund made"), decided("finish", answer="Done"),
    ]
    path = str(tmp_path / "state.db")
    async with AsyncSqliteSaver.from_conn_string(path) as saver:
        first, _ = support(*script[:6], saver=saver)
        assert (await first.ask("Refund ORD-12345", "t"))["interrupt"]

    async with AsyncSqliteSaver.from_conn_string(path) as saver:
        second, model = support(*script[6:], saver=saver)
        assert await second.is_waiting("t")
        result = await second.ask(None, "t", resume={"action": "approve"})

    assert (result["answer"], len(model.calls)) == ("Done", 2)
    assert [record["tool"] for record in result["tool_log"]] == ["check_order_status", "process_refund"]
    assert refunded()


@pytest.mark.parametrize("step, tone", [(CHECK_ORDER, "empathetic"), (CHECK_PAYMENT, "professional")])
async def test_reply_tone_depends_on_the_facts(step, tone):
    app, model = support(routed("billing"), planned("Check"), step, AIMessage(content="Checked"), decided("finish", answer="Done"))

    await app.ask("Is it OK?", "t")

    assert TONES[tone] in model.calls[-1][0].content


async def test_invalid_decision_is_asked_once_more():
    app, model = support(routed("billing"), structured(None), planned(reply="Which order?"))
    assert (await app.ask("Refund", "t"))["answer"] == "Which order?"

    app, model = support(routed("billing"), structured(None), structured(None))
    result = await app.ask("Refund", "t")
    assert (result["answer"], len(model.calls)) == (STOPPED_ANSWER, 3)
    assert "planner" in result["stop_reason"]


async def test_refusal_is_not_repeated():
    app, model = support(routed("billing"), structured(None, stop_reason="refusal"))

    result = await app.ask("Refund", "t")

    assert (result["answer"], len(model.calls)) == (REFUSED_ANSWER, 2)


async def test_step_limit_is_shared_with_the_plan(monkeypatch):
    monkeypatch.setattr(agents, "MAX_STEPS", 4)
    app, model = support(routed("billing"), planned("One", "Two"), AIMessage(content="Nothing"), decided("continue"))

    result = await app.ask("Help", "t")

    assert ("4 steps" in result["stop_reason"], len(model.calls)) == (True, 4)


def test_plan_and_replan_are_validated():
    with pytest.raises(ValidationError):
        Plan(goal="Refund", steps=[], reply=None)
    with pytest.raises(ValidationError):
        Plan(goal="Refund", steps=["Step"] * (MAX_PLAN_STEPS + 1), reply=None)
    with pytest.raises(ValidationError):
        RePlan(reasoning="Done", action="finish", steps=[], final_answer=None)
    with pytest.raises(ValidationError):
        RePlan(reasoning="Wrong plan", action="replan", steps=[], final_answer=None)
    assert RePlan(reasoning="Next", action="Continue", steps=[], final_answer=None).action == "continue"


async def test_internal_facts_never_look_like_text_from_the_customer():
    app, model = support(*refund_script())
    await app.ask("Refund please", "t")
    await app.ask(None, "t", resume={"action": "approve"})

    step, final = model.calls[-2], model.calls[-1]
    assert "REF-ORD-12345" in final[0].content
    for messages in (model.calls[1], step, final):
        assert [m.content for m in messages if m.type == "human"] == ["Refund please"]


async def test_operator_is_not_asked_about_an_order_that_is_already_refunded():
    app, model = support(
        routed("billing"), planned("Process the refund"), refund_call(), AIMessage(content="Refunded"), decided("replan", "Refund again"),
        refund_call(), AIMessage(content="It was already refunded"), decided("finish", answer="REF-ORD-12345"),
    )
    await app.ask("Refund please", "t")

    result = await app.ask(None, "t", resume={"action": "edit", "args": {"reason": "Checked by the operator"}})

    assert (result["interrupt"], result["answer"]) == (None, "REF-ORD-12345")
    assert [record["status"] for record in result["tool_log"]] == ["success", "error"]
    assert "already refunded, refund number REF-ORD-12345" in result["tool_log"][-1]["result"]
