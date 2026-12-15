import json

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

import tools
from tools import (
    calculate_budget,
    convert_currency,
    find_appartments,
    find_flights,
    get_weather,
    invalid_args_json,
    search_web,
)

APPARTMENTS_ARGS = {
    "location": "Lviv",
    "date_in": "2027-01-15",
    "date_out": "2027-01-18",
    "currency": "UAH",
    "min_price": 1000,
    "max_price": 3000,
}
FLIGHTS_ARGS = {"origin": "WAW", "destination": "BCN", "departure_date": "2027-01-15"}
WEATHER_ARGS = {"date": "2027-01-15", "location": "Lviv"}
PLACES = [{"name": "Lviv", "latitude": 49.84, "longitude": 24.02}]
REAL_ASYNC_CLIENT = httpx.AsyncClient


def mock_tavily(monkeypatch, results=None, error=None):
    class FakeAsyncTavilyClient:
        async def search(self, query, max_results):
            if error:
                raise error
            return {"results": results}

    monkeypatch.setattr(tools, "AsyncTavilyClient", FakeAsyncTavilyClient)


def mock_http(monkeypatch, handler):
    monkeypatch.setattr(
        tools.httpx,
        "AsyncClient",
        lambda **kwargs: REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler), **kwargs),
    )


def mock_weather_api(monkeypatch, places, forecast=None):
    def handler(request):
        return httpx.Response(200, json={"results": places} if "geocoding" in request.url.host else forecast)

    mock_http(monkeypatch, handler)


async def test_search_web_returns_results(monkeypatch):
    mock_tavily(monkeypatch, results=[{"title": "Lviv guide", "url": "https://example.com", "content": "Old Town"}])

    response = json.loads(await search_web.ainvoke({"query": "Lviv sights"}))

    assert response == {
        "status": "success",
        "tool_name": "search_web",
        "data": {"results": ["Lviv guide (https://example.com): Old Town"]},
    }


async def test_search_web_nothing_found(monkeypatch):
    mock_tavily(monkeypatch, results=[])

    response = json.loads(await search_web.ainvoke({"query": "Lviv sights"}))

    assert response["status"] == "error"
    assert "Nothing found" in response["error"]


async def test_search_web_service_error(monkeypatch):
    mock_tavily(monkeypatch, error=RuntimeError("invalid API key"))

    assert json.loads(await search_web.ainvoke({"query": "Lviv sights"})) == {
        "status": "error",
        "tool_name": "search_web",
        "error": "Search is unavailable: invalid API key",
    }


def daily_forecast(rain=0.0, showers=0.0, snow=0.0):
    return {
        "daily": {
            "temperature_2m_min": [-4.0],
            "temperature_2m_max": [-1.5],
            "precipitation_sum": [rain + showers + snow],
            "rain_sum": [rain],
            "showers_sum": [showers],
            "snowfall_sum": [snow],
            "cloud_cover_mean": [75],
            "wind_speed_10m_max": [12.3],
        }
    }


async def test_get_weather_returns_forecast(monkeypatch):
    mock_weather_api(monkeypatch, PLACES, daily_forecast(snow=2.0))

    response = json.loads(await get_weather.ainvoke(WEATHER_ARGS))

    assert response["status"] == "success"
    assert response["data"] == {
        "location": "Lviv",
        "date": "2027-01-15",
        "temperature_min": -4.0,
        "temperature_max": -1.5,
        "precipitation_mm": 2.0,
        "precipitation_type": "snow",
        "cloud_cover_percent": 75,
        "wind_speed_max_kmh": 12.3,
    }


@pytest.mark.parametrize(
    "forecast, expected",
    [
        (daily_forecast(), "none"),
        (daily_forecast(rain=1.0), "rain"),
        (daily_forecast(showers=1.0), "rain"),
        (daily_forecast(snow=1.0), "snow"),
        (daily_forecast(rain=1.0, snow=1.0), "rain and snow"),
    ],
)
async def test_get_weather_precipitation_type(monkeypatch, forecast, expected):
    mock_weather_api(monkeypatch, PLACES, forecast)

    response = json.loads(await get_weather.ainvoke(WEATHER_ARGS))

    assert response["data"]["precipitation_type"] == expected


@pytest.mark.parametrize(
    "places, forecast, message",
    [
        (None, None, "not found"),
        (PLACES, {"error": True, "reason": "out of allowed range"}, "out of allowed range"),
        (PLACES, {"daily": {"temperature_2m_min": [None], "temperature_2m_max": [None]}}, "not available yet"),
    ],
)
async def test_get_weather_without_forecast(monkeypatch, places, forecast, message):
    mock_weather_api(monkeypatch, places, forecast)

    response = json.loads(await get_weather.ainvoke(WEATHER_ARGS))

    assert response["status"] == "error"
    assert message in response["error"]


async def test_get_weather_service_error(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("no connection")

    mock_http(monkeypatch, handler)

    assert json.loads(await get_weather.ainvoke(WEATHER_ARGS)) == {
        "status": "error",
        "tool_name": "get_weather",
        "error": "Weather service is unavailable: no connection",
    }


def test_find_appartments_filters_by_price():
    response = json.loads(find_appartments.invoke(APPARTMENTS_ARGS))

    prices = [item["price"] for item in response["data"]["appartments"]]
    assert prices == [1200, 2640]


def test_find_appartments_nothing_in_budget():
    response = json.loads(find_appartments.invoke({**APPARTMENTS_ARGS, "min_price": 1, "max_price": 2}))

    assert response["status"] == "error"
    assert "No apartments found" in response["error"]


def test_find_flights_one_way():
    response = json.loads(find_flights.invoke(FLIGHTS_ARGS))

    assert {(item["origin"], item["destination"]) for item in response["data"]["flights"]} == {("WAW", "BCN")}


def test_find_flights_round_trip():
    response = json.loads(find_flights.invoke({**FLIGHTS_ARGS, "return_date": "2027-01-20"}))

    routes = {(item["origin"], item["destination"]) for item in response["data"]["flights"]}
    assert routes == {("WAW", "BCN"), ("BCN", "WAW")}


@pytest.mark.parametrize(
    "args, expected, rate",
    [
        ({"amount": 150, "from_currency": "EUR", "to_currency": "UAH"}, 7200, 48),
        ({"amount": 4800, "from_currency": "UAH", "to_currency": "EUR"}, 100, 0.0208),
        ({"amount": 110, "from_currency": "USD", "to_currency": "PLN"}, 430, 3.9091),
    ],
)
def test_convert_currency(args, expected, rate):
    response = json.loads(convert_currency.invoke(args))

    assert response["status"] == "success"
    assert response["data"]["converted_amount"] == expected
    assert response["data"]["rate"] == rate


def test_calculate_budget_converts_and_sums_items():
    items = [
        {"name": "Return flight", "cost": 90, "quantity": 2, "currency": "EUR"},
        {"name": "Apartment per night", "cost": 2640, "quantity": 3, "currency": "UAH"},
        {"name": "Park entry", "cost": 0, "currency": "EUR"},
    ]

    response = json.loads(calculate_budget.invoke({"items": items, "currency": "UAH"}))

    budget = response["data"]
    assert [line["total"] for line in budget["lines"]] == [8640, 7920, 0]
    assert budget["total"] == 16560
    assert budget["currency"] == "UAH"


def test_calculate_budget_in_euro():
    items = [{"name": "Tapas dinner", "cost": 1200, "quantity": 2, "currency": "UAH"}]

    response = json.loads(calculate_budget.invoke({"items": items, "currency": "EUR"}))

    assert response["data"]["total"] == 50


@pytest.mark.parametrize(
    "tool, args",
    [
        (search_web, {"query": ""}),
        (get_weather, {**WEATHER_ARGS, "date": "tomorrow"}),
        (find_appartments, {**APPARTMENTS_ARGS, "min_price": 5000}),
        (find_flights, {**FLIGHTS_ARGS, "destination": "WAW"}),
        (convert_currency, {"amount": 10, "from_currency": "EUR", "to_currency": "EUR"}),
        (calculate_budget, {"items": [], "currency": "UAH"}),
    ],
)
async def test_invalid_input_is_rejected(tool, args):
    with pytest.raises(ValidationError):
        await tool.ainvoke(args)


async def test_invalid_args_from_llm_become_json_error():
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([get_weather], handle_tool_errors=invalid_args_json))
    graph.add_edge(START, "tools")
    call = {"name": "get_weather", "args": {**WEATHER_ARGS, "date": "tomorrow"}, "id": "call-1", "type": "tool_call"}

    message = (await graph.compile().ainvoke({"messages": [AIMessage(content="", tool_calls=[call])]}))["messages"][-1]

    response = json.loads(message.content)
    assert message.status == "error"
    assert response["status"] == "error"
    assert response["tool_name"] == "get_weather"
    assert response["error"].startswith("Invalid arguments: date:")
