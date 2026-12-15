import pytest
from pydantic import ValidationError

from schemas import (
    Appartment,
    BudgetItem,
    CalculateBudgetRequest,
    CalculateBudgetResponse,
    ConvertCurrencyRequest,
    ConvertCurrencyResponse,
    FindAppartmentsRequest,
    FindAppartmentsResponse,
    FindFlightsRequest,
    FindFlightsResponse,
    Flight,
    GetWeatherRequest,
    GetWeatherResponse,
    SearchWebRequest,
    SearchWebResponse,
    ToolResponse,
)

SEARCH = {"query": "what to see in Lviv"}
WEATHER_REQUEST = {"date": "2027-01-15", "location": "Lviv"}
WEATHER = {
    **WEATHER_REQUEST,
    "temperature_min": -7.0,
    "temperature_max": -3.5,
    "precipitation_mm": 4.2,
    "precipitation_type": "snow",
    "cloud_cover_percent": 90,
    "wind_speed_max_kmh": 18.5,
}
APPARTMENTS_REQUEST = {
    "location": "Lviv",
    "date_in": "2027-01-15",
    "date_out": "2027-01-18",
    "currency": "UAH",
    "min_price": 500,
    "max_price": 1500,
}
APPARTMENT = {
    "price": 900,
    "currency": "UAH",
    "address": "Rynok Square 1",
    "rate": 4.7,
    "rooms": 2,
    "reviews": 120,
    "link": "https://example.com/1",
    "date_in": "2027-01-15",
    "date_out": "2027-01-18",
}
FLIGHTS_REQUEST = {"origin": "KBP", "destination": "LWO", "departure_date": "2027-01-15", "return_date": "2027-01-18"}
FLIGHT = {
    "price": 80,
    "currency": "EUR",
    "datetime_origin": "2027-01-15T10:30",
    "origin": "KBP",
    "destination": "LWO",
    "luggage": True,
    "company": "SkyUp",
}
CONVERT_REQUEST = {"amount": 150, "from_currency": "EUR", "to_currency": "UAH"}
CONVERT = {**CONVERT_REQUEST, "converted_amount": 7200, "rate": 48}
BUDGET_ITEM = {"name": "Apartment per night", "cost": 55, "quantity": 3, "currency": "EUR"}
BUDGET_REQUEST = {"items": [BUDGET_ITEM], "currency": "UAH"}
BUDGET_LINE = {"name": "Apartment per night", "quantity": 3, "unit_cost": 55, "original_currency": "EUR", "total": 7920}
BUDGET = {"currency": "UAH", "lines": [BUDGET_LINE, {**BUDGET_LINE, "name": "Museum", "total": 0}], "total": 7920}


@pytest.mark.parametrize(
    "model, data",
    [
        (SearchWebRequest, SEARCH),
        (SearchWebResponse, {"results": ["result"]}),
        (GetWeatherRequest, WEATHER_REQUEST),
        (GetWeatherResponse, WEATHER),
        (FindAppartmentsRequest, APPARTMENTS_REQUEST),
        (Appartment, APPARTMENT),
        (FindAppartmentsResponse, {"appartments": [APPARTMENT]}),
        (FindFlightsRequest, FLIGHTS_REQUEST),
        (Flight, FLIGHT),
        (FindFlightsResponse, {"flights": [FLIGHT]}),
        (ConvertCurrencyRequest, CONVERT_REQUEST),
        (ConvertCurrencyResponse, CONVERT),
        (BudgetItem, BUDGET_ITEM),
        (CalculateBudgetRequest, BUDGET_REQUEST),
        (CalculateBudgetResponse, BUDGET),
    ],
)
def test_valid_data_is_accepted(model, data):
    assert model(**data).model_dump() == data


@pytest.mark.parametrize(
    "model, data",
    [
        (SearchWebRequest, {"query": "   "}),
        (SearchWebRequest, {"query": "12345 !?"}),
        (FindAppartmentsRequest, {**APPARTMENTS_REQUEST, "location": "79000"}),
        (FindAppartmentsRequest, {**APPARTMENTS_REQUEST, "date_out": "2027-01-15"}),
        (GetWeatherRequest, {**WEATHER_REQUEST, "location": "   "}),
        (GetWeatherRequest, {**WEATHER_REQUEST, "date": "2027-13-45"}),
        (GetWeatherRequest, {**WEATHER_REQUEST, "date": "15.01.2027"}),
        (GetWeatherResponse, {**WEATHER, "date": "2027-02-30"}),
        (GetWeatherResponse, {**WEATHER, "temperature_min": 1.0}),
        (GetWeatherResponse, {**WEATHER, "precipitation_type": "hail"}),
        (GetWeatherResponse, {**WEATHER, "cloud_cover_percent": 120}),
        (GetWeatherResponse, {**WEATHER, "wind_speed_max_kmh": -1}),
        (FindAppartmentsRequest, {**APPARTMENTS_REQUEST, "location": ""}),
        (FindAppartmentsRequest, {**APPARTMENTS_REQUEST, "currency": "XXX"}),
        (FindAppartmentsRequest, {**APPARTMENTS_REQUEST, "min_price": -1}),
        (FindAppartmentsRequest, {**APPARTMENTS_REQUEST, "min_price": 2000}),
        (Appartment, {**APPARTMENT, "rate": 6}),
        (Appartment, {**APPARTMENT, "date_in": "tomorrow"}),
        (FindFlightsRequest, {**FLIGHTS_REQUEST, "origin": "Kyiv"}),
        (FindFlightsRequest, {**FLIGHTS_REQUEST, "destination": "KBP"}),
        (FindFlightsRequest, {**FLIGHTS_REQUEST, "return_date": "2027-01-01"}),
        (FindFlightsRequest, {**FLIGHTS_REQUEST, "departure_date": "2027-02-30"}),
        (Flight, {**FLIGHT, "datetime_origin": "2027-01-15"}),
        (Flight, {**FLIGHT, "datetime_origin": "2027-01-15T25:00"}),
        (ConvertCurrencyRequest, {**CONVERT_REQUEST, "amount": 0}),
        (ConvertCurrencyRequest, {**CONVERT_REQUEST, "to_currency": "GBP"}),
        (ConvertCurrencyRequest, {**CONVERT_REQUEST, "to_currency": "EUR"}),
        (BudgetItem, {**BUDGET_ITEM, "name": "123"}),
        (BudgetItem, {**BUDGET_ITEM, "cost": -5}),
        (BudgetItem, {**BUDGET_ITEM, "quantity": 0}),
        (CalculateBudgetRequest, {**BUDGET_REQUEST, "items": []}),
        (CalculateBudgetRequest, {**BUDGET_REQUEST, "currency": "hryvnia"}),
        (CalculateBudgetResponse, {**BUDGET, "total": 100}),
    ],
)
def test_invalid_data_is_rejected(model, data):
    with pytest.raises(ValidationError):
        model(**data)


def test_iata_codes_are_normalized():
    request = FindFlightsRequest(**{**FLIGHTS_REQUEST, "origin": " kbp "})
    assert request.origin == "KBP"


def test_currency_codes_are_normalized():
    request = ConvertCurrencyRequest(amount=10, from_currency=" eur ", to_currency="uah")
    assert (request.from_currency, request.to_currency) == ("EUR", "UAH")


def test_budget_item_quantity_defaults_to_one():
    assert BudgetItem(name="Museum ticket", cost=15, currency="EUR").quantity == 1


def test_one_way_flight():
    request = FindFlightsRequest(origin="KBP", destination="LWO", departure_date="2027-01-15")
    assert request.return_date is None


def test_tool_response_success():
    data = SearchWebResponse(results=["result"])
    response = ToolResponse[SearchWebResponse](status="success", tool_name="search_web", data=data)

    assert response.to_json() == '{"status":"success","tool_name":"search_web","data":{"results":["result"]}}'


def test_tool_response_note():
    data = SearchWebResponse(results=["result"])
    response = ToolResponse[SearchWebResponse](status="success", tool_name="search_web", data=data, note="Approved by the user.")

    assert response.to_json().endswith(',"note":"Approved by the user."}')


def test_tool_response_error():
    response = ToolResponse(status="error", tool_name="search_web", error="Search is unavailable")

    assert response.to_json() == '{"status":"error","tool_name":"search_web","error":"Search is unavailable"}'


@pytest.mark.parametrize(
    "data",
    [
        {"status": "success", "tool_name": "", "data": {"results": ["result"]}},
        {"status": "success", "tool_name": "search_web"},
        {"status": "success", "tool_name": "search_web", "data": {"results": ["result"]}, "error": "oops"},
        {"status": "error", "tool_name": "search_web"},
        {"status": "error", "tool_name": "search_web", "error": "oops", "data": {"results": ["result"]}},
        {"status": "done", "tool_name": "search_web", "data": {"results": ["result"]}},
    ],
)
def test_tool_response_status_must_match_payload(data):
    with pytest.raises(ValidationError):
        ToolResponse[SearchWebResponse](**data)
