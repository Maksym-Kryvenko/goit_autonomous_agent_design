import json

from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from fakes import ScriptedModel, calls_tools, tool_call
from support import mcp_server
from support.app import SupportApp
from support.mas_langgraph import build_support_graph
from support.schemas import Plan, RePlan, RouteDecision

TOOLS = [
    StructuredTool.from_function(function)
    for function in (mcp_server.check_order_status, mcp_server.process_refund, mcp_server.check_payment)
]
FAQ_INDEX = '[{"id": "refund-policy", "title": "Refund policy"}]'
REFUND = {"order_id": "ORD-12345", "reason": "The order is late"}


class ScriptedChatModel(ScriptedModel):
    def __init__(self, *responses):
        super().__init__(responses)
        self.bound = []

    def bind_tools(self, tools):
        self.bound.append({tool["name"] if isinstance(tool, dict) else tool.name for tool in tools})
        return self

    def with_structured_output(self, schema, **kwargs):
        return self


async def reply_prompt(facts: str, tone: str) -> str:
    return mcp_server.support_reply(facts, tone)


def support(*responses, saver=None, limiter=None) -> tuple[SupportApp, ScriptedChatModel]:
    model = ScriptedChatModel(*responses)
    graph = build_support_graph(model, TOOLS, FAQ_INDEX, reply_prompt, limiter)
    return SupportApp(graph.compile(checkpointer=saver or InMemorySaver())), model


def structured(parsed, stop_reason: str = "end_turn") -> dict:
    return {"raw": AIMessage(content="", response_metadata={"stop_reason": stop_reason}), "parsed": parsed, "parsing_error": None}


def routed(agent: str) -> dict:
    return structured(RouteDecision(reasoning="It fits", action=agent))


def planned(*steps: str, reply: str | None = None) -> dict:
    return structured(Plan(goal="Refund ORD-12345", steps=list(steps), reply=reply))


def decided(action: str, *steps: str, answer: str | None = None) -> dict:
    return structured(RePlan(reasoning="It fits", action=action, steps=list(steps), final_answer=answer))


def transfer(target: str) -> AIMessage:
    return calls_tools(tool_call(f"transfer_to_{target}", note="Customer wants a refund for ORD-12345"))


def refund_call() -> AIMessage:
    return calls_tools(tool_call("process_refund", **REFUND))


def refund_script(final: str = "Done") -> list:
    return [routed("billing"), planned("Process the refund"), refund_call(), AIMessage(content="Step report"), decided("finish", answer=final)]


def refunded() -> bool:
    return json.loads(mcp_server.check_order_status(order_id="ORD-12345"))["data"]["refunded"]
