import itertools

from langchain_core.messages import AIMessage

_ids = itertools.count(1)


class ScriptedModel:
    """Stands in for an LLM: returns the scripted responses in order and records every input."""

    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    async def ainvoke(self, messages, *args, **kwargs):
        self.calls.append(messages)
        return next(self.responses)


def tool_call(name: str, **args) -> dict:
    return {"name": name, "args": args, "id": f"call-{next(_ids)}", "type": "tool_call"}


def calls_tools(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def find_flights_call(departure_date: str = "2027-01-15") -> dict:
    return tool_call("find_flights", origin="WAW", destination="BCN", departure_date=departure_date)
