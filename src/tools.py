import json
import uuid

import httpx
from dotenv import load_dotenv
from langchain.tools import tool
from langgraph.prebuilt.tool_node import ToolInvocationError
from tavily import AsyncTavilyClient

from schemas import (
    Appartment,
    BudgetItem,
    BudgetLine,
    CalculateBudgetRequest,
    CalculateBudgetResponse,
    ConvertCurrencyRequest,
    ConvertCurrencyResponse,
    BookAppartmentRequest,
    BookFlightRequest,
    BookingResponse,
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

load_dotenv()

# temporary mocked, but should be replaced
EUR_RATES = {"EUR": 1, "USD": 1.1, "UAH": 48, "PLN": 4.3}


def convert_amount(amount: float, from_currency: str, to_currency: str) -> float:
    return amount / EUR_RATES[from_currency] * EUR_RATES[to_currency]

# temporary mocked, but should be replaced
MOCK_APPARTMENTS = [
    {"price_eur": 25, "street": "Station Street 12", "rate": 4.1, "rooms": 1, "reviews": 87},
    {"price_eur": 55, "street": "Market Square 3", "rate": 4.7, "rooms": 2, "reviews": 214},
    {"price_eur": 120, "street": "Park Avenue 8", "rate": 4.9, "rooms": 3, "reviews": 56},
]

# temporary mocked, but should be replaced
MOCK_FLIGHTS = [
    {"price": 45, "time": "07:30", "company": "Mock Airlines", "luggage": False},
    {"price": 90, "time": "15:10", "company": "Demo Air", "luggage": True},
]

def to_json(tool_name: str, output) -> str:
    return ToolResponse[type(output)](status="success", tool_name=tool_name, data=output).to_json()


def error_json(tool_name: str, message: str) -> str:
    return ToolResponse(status="error", tool_name=tool_name, error=message).to_json()


def add_note(content: str, note: str) -> str:
    return json.dumps({**json.loads(content), "note": note}, ensure_ascii=False, separators=(",", ":"))


def invalid_args_json(error: ToolInvocationError) -> str:
    _details = "; ".join(
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
        for item in (error.filtered_errors if error.filtered_errors is not None else error.source.errors())
    )
    return error_json(error.tool_name, f"Invalid arguments: {_details}. Fix them and call the tool again.")


@tool(args_schema=SearchWebRequest)
async def search_web(query: str) -> str:
    """
    Search the web for up-to-date public travel information that the knowledge base does not cover.

    Use it for sights and transport of cities other than Barcelona and Lisbon, events, news,
    opening hours and entry rules for passports other than Ukrainian.
    Use search_knowledge instead for the agency's own policies, the Barcelona and Lisbon guides,
    Barcelona transport and tourist tax, EU entry rules for Ukrainian citizens and tips for Spain.
    Do not use it to double-check facts or prices already found with search_knowledge: they are good enough to answer.
    Do not use it for weather, apartments, flights, currency conversion or budgets: there are separate tools for those.
    Example: query="what to see in Lviv in 2 days".
    """
    try:
        found = (await AsyncTavilyClient().search(query, max_results=5))["results"]
    except Exception as error:
        return error_json("search_web", f"Search is unavailable: {error}")
    if not found:
        return error_json("search_web", f"Nothing found for '{query}'. Try another query.")

    results = [f"{item['title']} ({item['url']}): {item['content'][:300]}" for item in found]
    return to_json("search_web", SearchWebResponse(results=results))


def get_precipitation_type(rain: float, snow: float) -> str:
    if rain > 0 and snow > 0:
        return "rain and snow"
    if snow > 0:
        return "snow"
    if rain > 0:
        return "rain"
    return "none"


@tool(args_schema=GetWeatherRequest)
async def get_weather(date: str, location: str) -> str:
    """
    Get the weather forecast for a city on a specific date (at most 15 days ahead).

    Use it when the user asks about the weather or what clothes to pack.
    Pass the city name in English.
    Example: location="Lviv", date="2026-12-15".
    """
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            places = (await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1},
            )).json().get("results")
            if not places:
                return error_json("get_weather", f"City '{location}' not found. Try the English name.")

            data = (await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": places[0]["latitude"],
                    "longitude": places[0]["longitude"],
                    "daily": (
                        "temperature_2m_min,temperature_2m_max,precipitation_sum,"
                        "rain_sum,showers_sum,snowfall_sum,cloud_cover_mean,wind_speed_10m_max"
                    ),
                    "timezone": "auto",
                    "start_date": date,
                    "end_date": date,
                },
            )).json()
    except (httpx.HTTPError, ValueError) as error:
        return error_json("get_weather", f"Weather service is unavailable: {error}")
    if data.get("error"):
        return error_json("get_weather", f"Forecast is unavailable: {data['reason']}")

    daily = {key: values[0] for key, values in data["daily"].items()}
    if any(value is None for value in daily.values()):
        return error_json("get_weather", f"Forecast for {date} is not available yet.")

    output = GetWeatherResponse(
        location=places[0]["name"],
        date=date,
        temperature_min=daily["temperature_2m_min"],
        temperature_max=daily["temperature_2m_max"],
        precipitation_mm=daily["precipitation_sum"],
        precipitation_type=get_precipitation_type(
            rain=daily["rain_sum"] + daily["showers_sum"],
            snow=daily["snowfall_sum"],
        ),
        cloud_cover_percent=daily["cloud_cover_mean"],
        wind_speed_max_kmh=daily["wind_speed_10m_max"],
    )
    return to_json("get_weather", output)


@tool(args_schema=FindAppartmentsRequest)
def find_appartments(
    location: str,
    date_in: str,
    date_out: str,
    currency: str,
    min_price: float,
    max_price: float,
) -> str:
    """Find apartments to rent in a city for the given dates within a nightly budget.

    Use it when the user is looking for accommodation. Returns demo data.
    Example: location="Lviv", date_in="2026-12-15", date_out="2026-12-18",
    currency="UAH", min_price=1000, max_price=3000.
    """
    appartments = [
        Appartment(
            price=round(convert_amount(item["price_eur"], "EUR", currency), 2),
            currency=currency,
            address=f"{location}, {item['street']}",
            rate=item["rate"],
            rooms=item["rooms"],
            reviews=item["reviews"],
            link=f"https://example.com/appartments/{number}",
            date_in=date_in,
            date_out=date_out,
        )
        for number, item in enumerate(MOCK_APPARTMENTS, start=1)
    ]
    matching = [item for item in appartments if min_price <= item.price <= max_price]
    if not matching:
        prices = ", ".join(str(item.price) for item in appartments)
        return error_json(
            "find_appartments",
            f"No apartments found within {min_price}-{max_price} {currency}. Available nightly prices: {prices}.",
        )

    return to_json("find_appartments", FindAppartmentsResponse(appartments=matching))


@tool(args_schema=FindFlightsRequest)
def find_flights(origin: str, destination: str, departure_date: str, return_date: str | None = None) -> str:
    """Find flights between two airports by their IATA codes.

    Use it when the user asks about tickets or flights.
    Omit return_date for a one-way ticket. Returns demo data.
    Example: origin="WAW", destination="BCN", departure_date="2026-12-15", return_date="2026-12-20".
    """
    routes = [(origin, destination, departure_date)]
    if return_date:
        routes.append((destination, origin, return_date))

    flights = [
        Flight(
            price=item["price"],
            currency="EUR",
            datetime_origin=f"{day}T{item['time']}",
            origin=start,
            destination=end,
            luggage=item["luggage"],
            company=item["company"],
        )
        for start, end, day in routes
        for item in MOCK_FLIGHTS
    ]
    return to_json("find_flights", FindFlightsResponse(flights=flights))


@tool(args_schema=ConvertCurrencyRequest)
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """
    Convert an amount of money between EUR, USD, UAH and PLN.

    Use it when the user wants a single price in another currency. Uses demo exchange rates.
    For the total of several expenses use calculate_budget: it converts every item itself.
    Example: amount=150, from_currency="EUR", to_currency="UAH".
    """
    output = ConvertCurrencyResponse(
        amount=amount,
        from_currency=from_currency,
        converted_amount=round(convert_amount(amount, from_currency, to_currency), 2),
        to_currency=to_currency,
        rate=round(convert_amount(1, from_currency, to_currency), 4),
    )
    return to_json("convert_currency", output)


@tool(args_schema=CalculateBudgetRequest)
def calculate_budget(items: list[BudgetItem], currency: str) -> str:
    """
    Calculate the total trip budget from a list of expenses, in one currency.

    Use it whenever the user asks how much a trip costs. Each item has a name, the cost of one unit,
    a quantity (nights, tickets, people, days) and its own currency (EUR, USD, UAH, PLN):
    costs in other currencies are converted with demo exchange rates.
    Example: items=[{"name": "Return flight WAW-BCN", "cost": 90, "quantity": 2, "currency": "EUR"},
    {"name": "Apartment per night", "cost": 2640, "quantity": 3, "currency": "UAH"}], currency="UAH".
    """
    lines = []
    for item in (BudgetItem.model_validate(item) for item in items):
        lines.append(BudgetLine(
            name=item.name,
            quantity=item.quantity,
            unit_cost=item.cost,
            original_currency=item.currency,
            total=round(convert_amount(item.cost * item.quantity, item.currency, currency), 2),
        ))
    output = CalculateBudgetResponse(currency=currency, lines=lines, total=round(sum(line.total for line in lines), 2))
    return to_json("calculate_budget", output)


@tool(args_schema=BookFlightRequest)
def book_flight(
    passenger_name: str,
    origin: str,
    destination: str,
    datetime_origin: str,
    company: str,
    price: float,
    currency: str,
) -> str:
    """
    Book and pay for a flight. IRREVERSIBLE: it charges the customer.

    Call it only when the user explicitly asked to book, gave the passenger's full name,
    and the flight is an exact offer returned by find_flights (same company, time and price).
    The user is asked to approve the booking before it runs.
    """
    output = BookingResponse(
        booking_id=f"FL-{uuid.uuid4().hex[:8].upper()}",
        status="confirmed",
        summary=f"{company} flight {origin} -> {destination} on {datetime_origin} for {passenger_name}",
        total_price=price,
        currency=currency,
    )
    return to_json("book_flight", output)


@tool(args_schema=BookAppartmentRequest)
def book_appartment(
    guest_name: str,
    address: str,
    date_in: str,
    date_out: str,
    total_price: float,
    currency: str,
) -> str:
    """
    Book and pay for an appartment. IRREVERSIBLE: it charges the customer.

    Call it only when the user explicitly asked to book, gave the guest's full name,
    and the appartment is an exact offer returned by find_appartments (same address, dates and price).
    The user is asked to approve the booking before it runs.
    """
    output = BookingResponse(
        booking_id=f"AP-{uuid.uuid4().hex[:8].upper()}",
        status="confirmed",
        summary=f"Appartment at {address} from {date_in} to {date_out} for {guest_name}",
        total_price=total_price,
        currency=currency,
    )
    return to_json("book_appartment", output)
