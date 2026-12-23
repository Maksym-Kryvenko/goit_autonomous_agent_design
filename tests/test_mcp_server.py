import json

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.server.fastmcp.exceptions import ToolError

from support.agents import content_text
from support.app import mcp_session, server_connection
from support.mcp_server import TONES, mcp

TOOL_NAMES = {"check_order_status", "process_refund", "check_payment", "search_faq"}


@pytest.fixture(autouse=True)
def refunds_db(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_REFUNDS_DB", str(tmp_path / "refunds.db"))


async def call(tool: str, **args) -> dict:
    _content, _ = await mcp.call_tool(tool, args)
    return json.loads(_content[0].text)


async def test_every_tool_is_listed_with_a_description_and_typed_arguments():
    tools = await mcp.list_tools()

    assert {tool.name for tool in tools} == TOOL_NAMES
    for tool in tools:
        assert "Args:" in tool.description
        assert tool.inputSchema["required"]
        assert all(field["type"] == "string" for field in tool.inputSchema["properties"].values())


async def test_order_status_explains_the_delay():
    result = await call("check_order_status", order_id="ORD-12345")

    assert result["status"] == "success"
    assert result["data"]["status"] == "shipped"
    assert result["data"]["delay_reason"]
    assert result["data"]["expected_delivery"] < result["data"]["new_expected_delivery"]
    assert result["data"]["refunded"] is False


async def test_payment_is_found():
    result = await call("check_payment", payment_id="PAY-67890")

    assert result["status"] == "success"
    assert (result["data"]["order_id"], result["data"]["amount"], result["data"]["status"]) == ("ORD-67890", 890.0, "paid")


@pytest.mark.parametrize("tool, args, error", [
    ("check_order_status", {"order_id": "ORD-99999"}, "not found"),
    ("check_order_status", {"order_id": "12345"}, "Invalid arguments"),
    ("check_payment", {"payment_id": "PAY-99999"}, "not found"),
    ("process_refund", {"order_id": "ORD-99999", "reason": "late order"}, "not found"),
    ("process_refund", {"order_id": "ORD-12345", "reason": "x"}, "Invalid arguments"),
    ("process_refund", {"order_id": "ORD-22222", "reason": "late order"}, "nothing to refund"),
    ("search_faq", {"query": "a"}, "Invalid arguments"),
])
async def test_errors_are_json(tool, args, error):
    result = await call(tool, **args)

    assert result["status"] == "error"
    assert error in result["error"]


async def test_missing_argument_is_rejected_by_the_protocol():
    with pytest.raises(ToolError, match="order_id"):
        await mcp.call_tool("check_order_status", {})


async def test_refund_takes_the_amount_from_the_order_and_is_visible_everywhere():
    result = await call("process_refund", order_id="ORD-12345", reason="late order")

    assert result["data"]["amount"] == 1500.0
    assert result["data"]["refund_id"] == "REF-ORD-12345"
    order = (await call("check_order_status", order_id="ORD-12345"))["data"]
    assert (order["refunded"], order["refund_id"]) == (True, "REF-ORD-12345")
    assert (await call("check_payment", payment_id="PAY-12345"))["data"]["status"] == "refunded"


async def test_second_refund_is_rejected():
    await call("process_refund", order_id="ORD-12345", reason="late order")

    result = await call("process_refund", order_id="ORD-12345", reason="late order")

    assert "already refunded" in result["error"]


async def test_faq_finds_the_article():
    result = await call("search_faq", query="my parcel is late, can I get my money back?")

    assert "late-delivery" in [article["id"] for article in result["data"]]


async def test_faq_resource_lists_articles_that_the_search_can_return():
    assert [str(resource.uri) for resource in await mcp.list_resources()] == ["faq://general"]

    contents = list(await mcp.read_resource("faq://general"))
    index = json.loads(contents[0].content)

    assert contents[0].mime_type == "application/json"
    assert {"id": "refund-policy", "title": "Refund policy"} in index
    found = await call("search_faq", query="refund policy")
    assert {article["id"] for article in found["data"]} <= {article["id"] for article in index}


async def test_reply_prompt_describes_its_arguments():
    prompt = (await mcp.list_prompts())[0]

    assert prompt.name == "support_reply"
    assert {argument.name: argument.required for argument in prompt.arguments} == {"issue_summary": True, "tone": False}
    assert all(argument.description for argument in prompt.arguments)


@pytest.mark.parametrize("args, tone", [({}, "professional"), ({"tone": "empathetic"}, "empathetic"), ({"tone": "concise"}, "concise")])
async def test_reply_prompt_contains_the_facts_and_the_tone(args, tone):
    result = await mcp.get_prompt("support_reply", {"issue_summary": "ORD-12345 is refunded: 1500 UAH", **args})

    text = result.messages[0].content.text
    assert "ORD-12345 is refunded: 1500 UAH" in text
    assert TONES[tone] in text


@pytest.mark.parametrize("args", [{"issue_summary": "Late order", "tone": "rude"}, {"tone": "concise"}])
async def test_reply_prompt_rejects_invalid_arguments(args):
    with pytest.raises(ValueError):
        await mcp.get_prompt("support_reply", args)


async def test_real_stdio_server_keeps_refunds_between_sessions():
    async def use(name: str, args: dict) -> dict:
        async with mcp_session() as session:
            by_name = {tool.name: tool for tool in await load_mcp_tools(session)}
            assert set(by_name) == TOOL_NAMES
            return json.loads(content_text(await by_name[name].ainvoke(args)))

    refund = await use("process_refund", {"order_id": "ORD-67890", "reason": "wrong colour"})
    order = await use("check_order_status", {"order_id": "ORD-67890"})

    assert refund["status"] == "success"
    assert order["data"]["refunded"] is True


async def test_real_stdio_server_gives_the_resource_and_the_prompt_to_langchain():
    client = MultiServerMCPClient({"support": server_connection()})

    resources = await client.get_resources("support", uris="faq://general")
    messages = await client.get_prompt("support", "support_reply", arguments={"issue_summary": "Late order", "tone": "concise"})

    assert "refund-policy" in resources[0].as_string()
    assert "Late order" in messages[0].content
