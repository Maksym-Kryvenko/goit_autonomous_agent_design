import json

import httpx
import pytest
from pydantic import ValidationError

import tools
from tools import find_appartments, find_flights, get_weather, search_web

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

    assert response["tool_name"] == "search_web"
    assert response["output"]["results"] == ["Lviv guide (https://example.com): Old Town"]


async def test_search_web_nothing_found(monkeypatch):
    mock_tavily(monkeypatch, results=[])

    assert "Nothing found" in await search_web.ainvoke({"query": "Lviv sights"})


async def test_search_web_service_error(monkeypatch):
    mock_tavily(monkeypatch, error=RuntimeError("invalid API key"))

    assert await search_web.ainvoke({"query": "Lviv sights"}) == "Search is unavailable: invalid API key"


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

    assert response["output"] == {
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

    assert response["output"]["precipitation_type"] == expected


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

    assert message in await get_weather.ainvoke(WEATHER_ARGS)


async def test_get_weather_service_error(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("no connection")

    mock_http(monkeypatch, handler)

    assert await get_weather.ainvoke(WEATHER_ARGS) == "Weather service is unavailable: no connection"


def test_find_appartments_filters_by_price():
    response = json.loads(find_appartments.invoke(APPARTMENTS_ARGS))

    prices = [item["price"] for item in response["output"]["appartments"]]
    assert prices == [1200, 2640]


def test_find_appartments_nothing_in_budget():
    result = find_appartments.invoke({**APPARTMENTS_ARGS, "min_price": 1, "max_price": 2})

    assert "No apartments found" in result


def test_find_flights_one_way():
    response = json.loads(find_flights.invoke(FLIGHTS_ARGS))

    assert {(item["origin"], item["destination"]) for item in response["output"]["flights"]} == {("WAW", "BCN")}


def test_find_flights_round_trip():
    response = json.loads(find_flights.invoke({**FLIGHTS_ARGS, "return_date": "2027-01-20"}))

    routes = {(item["origin"], item["destination"]) for item in response["output"]["flights"]}
    assert routes == {("WAW", "BCN"), ("BCN", "WAW")}


@pytest.mark.parametrize(
    "tool, args",
    [
        (search_web, {"query": ""}),
        (get_weather, {**WEATHER_ARGS, "date": "tomorrow"}),
        (find_appartments, {**APPARTMENTS_ARGS, "min_price": 5000}),
        (find_flights, {**FLIGHTS_ARGS, "destination": "WAW"}),
    ],
)
async def test_invalid_input_is_rejected(tool, args):
    with pytest.raises(ValidationError):
        await tool.ainvoke(args)
