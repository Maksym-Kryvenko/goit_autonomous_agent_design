import json

import pytest

from support import mcp_server
from support.app import mcp_tools
from support.agents import content_text


@pytest.fixture(autouse=True)
def refunds_db(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_REFUNDS_DB", str(tmp_path / "refunds.db"))


def call(tool, **kwargs) -> dict:
    return json.loads(tool(**kwargs))


def test_order_status_explains_the_delay():
    result = call(mcp_server.check_order_status, order_id="ORD-12345")

    assert result["status"] == "success"
    assert result["data"]["status"] == "shipped"
    assert result["data"]["delay_reason"]
    assert result["data"]["expected_delivery"] < result["data"]["new_expected_delivery"]
    assert result["data"]["refunded"] is False


@pytest.mark.parametrize("tool, args, error", [
    (mcp_server.check_order_status, {"order_id": "ORD-99999"}, "not found"),
    (mcp_server.check_order_status, {"order_id": "12345"}, "Invalid arguments"),
    (mcp_server.check_payment, {"payment_id": "PAY-99999"}, "not found"),
    (mcp_server.process_refund, {"order_id": "ORD-99999", "reason": "late order"}, "not found"),
    (mcp_server.process_refund, {"order_id": "ORD-12345", "reason": "x"}, "Invalid arguments"),
    (mcp_server.process_refund, {"order_id": "ORD-22222", "reason": "late order"}, "nothing to refund"),
])
def test_errors_are_json(tool, args, error):
    result = call(tool, **args)

    assert result["status"] == "error"
    assert error in result["error"]


def test_refund_takes_the_amount_from_the_order_and_is_visible_everywhere():
    result = call(mcp_server.process_refund, order_id="ORD-12345", reason="late order")

    assert result["data"]["amount"] == 1500.0
    assert result["data"]["refund_id"] == "REF-ORD-12345"
    order = call(mcp_server.check_order_status, order_id="ORD-12345")["data"]
    assert (order["refunded"], order["refund_id"]) == (True, "REF-ORD-12345")
    assert call(mcp_server.check_payment, payment_id="PAY-12345")["data"]["status"] == "refunded"


def test_second_refund_is_rejected():
    call(mcp_server.process_refund, order_id="ORD-12345", reason="late order")

    result = call(mcp_server.process_refund, order_id="ORD-12345", reason="late order")

    assert "already refunded" in result["error"]


def test_faq_finds_the_article():
    result = call(mcp_server.search_faq, query="my parcel is late, can I get my money back?")

    assert "late-delivery" in [article["id"] for article in result["data"]]


async def test_real_stdio_server_keeps_refunds_between_sessions():
    async def use(name: str, args: dict) -> dict:
        async with mcp_tools() as tools:
            by_name = {tool.name: tool for tool in tools}
            assert set(by_name) == {"check_order_status", "process_refund", "check_payment", "search_faq"}
            return json.loads(content_text(await by_name[name].ainvoke(args)))

    refund = await use("process_refund", {"order_id": "ORD-67890", "reason": "wrong colour"})
    order = await use("check_order_status", {"order_id": "ORD-67890"})

    assert refund["status"] == "success"
    assert order["data"]["refunded"] is True
