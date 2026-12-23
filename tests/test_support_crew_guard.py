import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from support import mcp_server
from support.crew.guard import guarded_call
from support.guardrails import REMOVED_TEXT

REFUND = {"order_id": "ORD-12345", "reason": "The order is late"}


@pytest.fixture(autouse=True)
def refunds_db(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_REFUNDS_DB", str(tmp_path / "refunds.db"))


def run(tool: str, args: dict) -> str:
    return getattr(mcp_server, tool)(**args)


def nobody(request: dict) -> dict:
    raise AssertionError("The operator must not be asked")


def refund(decide, agent: str = "billing", args: dict = REFUND) -> dict:
    return json.loads(guarded_call(agent, "process_refund", args, run, decide))


def refunded(order_id: str = "ORD-12345") -> bool:
    return json.loads(mcp_server.check_order_status(order_id=order_id))["data"]["refunded"]


def test_approved_refund_runs_and_the_operator_sees_the_real_amount():
    requests = []

    result = refund(lambda request: requests.append(request) or {"action": "approve"})

    assert result["status"] == "success"
    assert (requests[0]["amount"], requests[0]["order_status"]) == (1500.0, "shipped")
    assert refunded()


def test_operator_can_edit_the_reason():
    refund(lambda request: {"action": "edit", "args": {"reason": "Carrier delay"}})

    with mcp_server.refunds_db() as conn:
        assert conn.execute("SELECT reason FROM refunds").fetchall() == [("Carrier delay",)]


@pytest.mark.parametrize("decision, message", [
    ({"action": "reject", "reason": "parcel arrived"}, "parcel arrived"),
    ({"action": ""}, "the decision was unclear"),
    (None, "the decision was unclear"),
    ({"action": "edit", "args": {"order_id": "ORD-67890"}}, "Only these arguments can be edited"),
])
def test_refund_does_not_run_without_a_clear_approval(decision, message):
    assert message in refund(lambda request: decision)["error"]
    assert not refunded()
    assert not refunded("ORD-67890")


@pytest.mark.parametrize("error", [RuntimeError("bug"), EOFError(), KeyboardInterrupt()])
def test_an_error_while_asking_the_operator_blocks_the_refund(error):
    def broken(request):
        raise error

    assert "the operator is not available" in refund(broken)["error"]
    assert not refunded()


@pytest.mark.parametrize("agent, args, message", [
    ("orders", REFUND, "not allowed"),
    ("tech", REFUND, "not allowed"),
    ("billing", {**REFUND, "order_id": "ORD-1"}, "order_id"),
    ("billing", {**REFUND, "order_id": "ORD-99999"}, "not found"),
])
def test_bad_calls_are_blocked_before_the_operator_is_asked(agent, args, message):
    assert message in refund(nobody, agent, args)["error"]


def test_parallel_refunds_ask_the_operator_one_at_a_time():
    active, overlaps = [], []

    def slow_approve(request):
        active.append(1)
        overlaps.append(len(active))
        time.sleep(0.05)
        active.pop()
        return {"action": "approve"}

    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda _: refund(slow_approve)["status"], range(3)))

    assert max(overlaps) == 1
    assert sorted(results) == ["error", "error", "success"]


def test_injection_in_a_tool_result_is_removed():
    result = json.loads(guarded_call("orders", "check_order_status", {"order_id": "ORD-11111"}, run, nobody))

    assert result["data"]["customer_note"] == REMOVED_TEXT


def test_a_broken_tool_returns_an_error():
    def broken(tool, args):
        raise ConnectionError("server is down")

    assert "server is down" in json.loads(guarded_call("tech", "search_faq", {"query": "login"}, broken, nobody))["error"]


def test_operator_is_not_asked_about_an_order_that_is_already_refunded():
    refund(lambda request: {"action": "approve"})

    assert "already refunded, refund number REF-ORD-12345" in refund(nobody)["error"]
