import re
from datetime import date, datetime
from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Currency = Literal["EUR", "USD", "UAH", "PLN"]
PrecipitationType = Literal["none", "rain", "snow", "rain and snow"]

DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"
DATETIME_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$"
IATA_PATTERN = r"^[A-Z]{3}$"


class ToolResponse[T: BaseModel](BaseModel):
    """
    Standard response of every tool: data on success, an error message on failure.
    """
    status: Literal["success", "error"] = Field(..., description="Whether the tool call succeeded.")
    tool_name: str = Field(..., description="The name of the tool.", min_length=1)
    data: T | None = Field(None, description="The tool result (only when status is success).")
    error: str | None = Field(None, description="What went wrong and how to fix it (only when status is error).", min_length=1)
    note: str | None = Field(None, description="Context added outside the tool, e.g. the user's approval of a risky action.", min_length=1)

    @model_validator(mode="after")
    def validate_status(self):
        if self.status == "success" and (self.data is None or self.error is not None):
            raise ValueError("A successful response must have data and no error.")
        if self.status == "error" and (self.error is None or self.data is not None):
            raise ValueError("An error response must have an error and no data.")
        return self

    def to_json(self) -> str:
        _unused = {"error"} if self.status == "success" else {"data"}
        return self.model_dump_json(exclude=_unused | ({"note"} if self.note is None else set()))

### ------------------------------- ### SEARCH WEB TOOL ### -------------------------------- ###
class SearchWebRequest(BaseModel):
    """
    Represents the request to the search_web tool.
    """
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., description="The search query.", min_length=1)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value):
        if not any(char.isalpha() for char in value):
            raise ValueError("Query must contain at least one letter.")
        return value

class SearchWebResponse(BaseModel):
    """
    Represents the response from the search_web tool.
    """
    results: list[str] = Field(..., description="A list of search results.")

### ------------------------------- ### GET WEATHER TOOL ### ------------------------------- ###
class GetWeatherRequest(BaseModel):
    """
    Represents the request to the get_weather tool.
    """
    model_config = ConfigDict(str_strip_whitespace=True)

    date: str = Field(..., description="The date for which to get the weather (YYYY-MM-DD).", pattern=DATE_PATTERN)
    location: str = Field(..., description="The location for which to get the weather.", min_length=1)

    @field_validator("date")
    @classmethod
    def validate_date(cls, value):
        try:
            date.fromisoformat(value)
        except ValueError:
            raise ValueError("Incorrect date is provided.")
        return value

class GetWeatherResponse(BaseModel):
    """
    Represents the response from the get_weather tool.
    """
    location: str = Field(..., description="The location for which the weather is reported.")
    date: str = Field(..., description="The date for which the weather is reported.", pattern=DATE_PATTERN)
    temperature_min: float = Field(..., description="Minimum air temperature for the day, °C.")
    temperature_max: float = Field(..., description="Maximum air temperature for the day, °C.")
    precipitation_mm: float = Field(..., description="Total precipitation for the day, mm.", ge=0)
    precipitation_type: PrecipitationType = Field(..., description="Type of precipitation for the day.")
    cloud_cover_percent: float = Field(..., description="Mean cloud cover for the day, %.", ge=0, le=100)
    wind_speed_max_kmh: float = Field(..., description="Maximum wind speed at 10 m for the day, km/h.", ge=0)

    @field_validator("date")
    @classmethod
    def validate_date(cls, value):
        try:
            date.fromisoformat(value)
        except ValueError:
            raise ValueError("Incorrect date is provided.")
        return value

    @model_validator(mode="after")
    def validate_temperatures(self):
        if self.temperature_min > self.temperature_max:
            raise ValueError("Min temperature cannot be bigger than max temperature.")
        return self

### ---------------------------- ### FIND APPARTMENTS TOOL ### ----------------------------- ###
class FindAppartmentsRequest(BaseModel):
    """
    Represents the request to the find_appartments tool.
    """
    model_config = ConfigDict(str_strip_whitespace=True)

    location: str = Field(..., description="The location to search for appartments.", min_length=1)
    date_in: str = Field(..., description="The check-in date (YYYY-MM-DD).", pattern=DATE_PATTERN)
    date_out: str = Field(..., description="The check-out date (YYYY-MM-DD).", pattern=DATE_PATTERN)
    currency: Currency = Field(..., description="The price currency.")
    min_price: float = Field(..., description="The minimum price of the appartment per night.", ge=0)
    max_price: float = Field(..., description="The maximum price of the appartment per night.", ge=0)

    @field_validator("location")
    @classmethod
    def validate_location(cls, value):
        if not any(char.isalpha() for char in value):
            raise ValueError("Location must contain at least one letter.")
        return value

    @field_validator("date_in", "date_out")
    @classmethod
    def validate_date(cls, value):
        try:
            date.fromisoformat(value)
        except ValueError:
            raise ValueError("Incorrect date is provided.")
        return value

    @model_validator(mode="after")
    def validate_dates(self):
        if self.date_out <= self.date_in:
            raise ValueError("Check-out date must be after check-in date.")
        return self

    @model_validator(mode="after")
    def validate_prices(self):
        if self.min_price > self.max_price:
            raise ValueError("Min price cannot be bigger than max price.")
        return self

class Appartment(BaseModel):
    price: float
    currency: Currency
    address: str
    rate: float = Field(..., description="Appartments rating.", gt=0, le=5)
    rooms: int
    reviews: int = Field(..., ge=0)
    link: str
    date_in: str
    date_out: str

    @field_validator("date_in", "date_out")
    @classmethod
    def validate_date(cls, value):
        try:
            date.fromisoformat(value)
        except ValueError:
            raise ValueError("Incorrect date is provided.")
        return value

class FindAppartmentsResponse(BaseModel):
    """
    Represents the response from the find_appartments tool.
    """
    appartments: list[Appartment] = Field(..., description="A list of available appartments with details.")

### ------------------------------ ### FIND FLIGHTS TOOL ### ------------------------------- ###
class FindFlightsRequest(BaseModel):
    """
    Represents the request to the find_flights tool.
    """
    model_config = ConfigDict(str_strip_whitespace=True)

    origin: str = Field(..., description="IATA code for the origin location for the flight.", pattern=IATA_PATTERN)
    destination: str = Field(..., description="IATA code for the destination location for the flight.", pattern=IATA_PATTERN)
    departure_date: str = Field(..., description="The departure date for the flight (YYYY-MM-DD).", pattern=DATE_PATTERN)
    return_date: str | None = Field(None, description="The return date for the flight (YYYY-MM-DD). None for one-way flights.", pattern=DATE_PATTERN)

    @field_validator("origin", "destination", mode="before")
    @classmethod
    def validate_location(cls, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Location cannot be empty.")
        value = value.strip().upper()
        if not re.match(IATA_PATTERN, value):
            raise ValueError("Location must be a valid IATA code (3 uppercase letters).")
        return value

    @field_validator("departure_date", "return_date")
    @classmethod
    def validate_date(cls, value):
        if value is None:
            return value
        try:
            date.fromisoformat(value)
        except ValueError:
            raise ValueError("Incorrect date is provided.")
        return value

    @model_validator(mode="after")
    def validate_dates(self):
        if self.return_date and self.return_date < self.departure_date:
            raise ValueError("Return date cannot be before departure date.")
        return self

    @model_validator(mode="after")
    def validate_locations(self):
        if self.origin == self.destination:
            raise ValueError("Origin and destination cannot be the same.")
        return self

class Flight(BaseModel):
    price: float
    currency: Currency
    datetime_origin: str = Field(..., description="Departure date and time (YYYY-MM-DDTHH:MM).", pattern=DATETIME_PATTERN)
    origin: str = Field(..., description="IATA code for the origin location for the flight.", pattern=IATA_PATTERN)
    destination: str = Field(..., description="IATA code for the destination location for the flight.", pattern=IATA_PATTERN)
    luggage: bool = Field(..., description="True if it is included, otherwise - False.")
    company: str

    @field_validator("datetime_origin")
    @classmethod
    def validate_datetime(cls, value):
        try:
            datetime.fromisoformat(value)
        except ValueError:
            raise ValueError("Incorrect date is provided.")
        return value

class FindFlightsResponse(BaseModel):
    """
    Represent the response from find_flights tool.
    """
    flights: list[Flight] = Field(..., description="A list of available flights with details.")


### --------------------------- ### CONVERT CURRENCY TOOL ### ---------------------------- ###
def normalize_currency(value):
    return value.strip().upper() if isinstance(value, str) else value

class ConvertCurrencyRequest(BaseModel):
    """
    Represents the request to the convert_currency tool.
    """
    amount: float = Field(..., description="The amount of money to convert.", gt=0)
    from_currency: Currency = Field(..., description="The currency of the amount.")
    to_currency: Currency = Field(..., description="The currency to convert to.")

    @field_validator("from_currency", "to_currency", mode="before")
    @classmethod
    def validate_currency(cls, value):
        return normalize_currency(value)

    @model_validator(mode="after")
    def validate_currencies(self):
        if self.from_currency == self.to_currency:
            raise ValueError("Source and target currencies must be different.")
        return self

class ConvertCurrencyResponse(BaseModel):
    """
    Represents the response from the convert_currency tool.
    """
    amount: float = Field(..., description="The original amount.", gt=0)
    from_currency: Currency = Field(..., description="The original currency.")
    converted_amount: float = Field(..., description="The amount in the target currency.", ge=0)
    to_currency: Currency = Field(..., description="The target currency.")
    rate: float = Field(..., description="How much of the target currency one unit of the original currency buys.", gt=0)

### --------------------------- ### CALCULATE BUDGET TOOL ### ---------------------------- ###
class BudgetItem(BaseModel):
    """
    One expense of the trip.
    """
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., description="What the money is spent on, e.g. 'Hotel, 3 nights'.", min_length=1)
    cost: float = Field(..., description="The cost of one unit (one night, one ticket, one person...).", ge=0)
    quantity: int = Field(1, description="How many units (nights, tickets, people...).", ge=1, le=100)
    currency: Currency = Field(..., description="The currency of the cost.")

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):
        if not any(char.isalpha() for char in value):
            raise ValueError("Item name must contain at least one letter.")
        return value

    @field_validator("currency", mode="before")
    @classmethod
    def validate_currency(cls, value):
        return normalize_currency(value)

class CalculateBudgetRequest(BaseModel):
    """
    Represents the request to the calculate_budget tool.
    """
    items: list[BudgetItem] = Field(..., description="The trip expenses.", min_length=1, max_length=50)
    currency: Currency = Field(..., description="The currency of the budget total.")

    @field_validator("currency", mode="before")
    @classmethod
    def validate_currency(cls, value):
        return normalize_currency(value)

class BudgetLine(BaseModel):
    name: str = Field(..., description="The expense name.", min_length=1)
    quantity: int = Field(..., description="How many units.", ge=1)
    unit_cost: float = Field(..., description="The cost of one unit in the original currency.", ge=0)
    original_currency: Currency = Field(..., description="The original currency of the cost.")
    total: float = Field(..., description="quantity * unit_cost in the budget currency.", ge=0)

class CalculateBudgetResponse(BaseModel):
    """
    Represents the response from the calculate_budget tool.
    """
    currency: Currency = Field(..., description="The currency of all totals.")
    lines: list[BudgetLine] = Field(..., description="Every expense converted to the budget currency.", min_length=1)
    total: float = Field(..., description="The sum of all lines.", ge=0)

    @model_validator(mode="after")
    def validate_total(self):
        if abs(sum(line.total for line in self.lines) - self.total) > 0.01 * len(self.lines):
            raise ValueError("Total must be the sum of all lines.")
        return self


### ------------------------------------ ### AGENT ### ------------------------------------- ###
class AgentResponse(BaseModel):
    """
    Final answer of the travel agent.
    """
    answer: str = Field(..., description="Complete answer to the user's question.", min_length=1)
    confidence: float = Field(..., description="Confidence in the answer, from 0 to 1.", ge=0, le=1)
    sources: list[str] = Field(default_factory=list, description="Tool names or URLs the answer is based on.")

### --------------------------------- ### AGENT STATE ### ---------------------------------- ###
class ReActState(BaseModel):
    run_id: str
    trajectory_step: int = 0
    step_count: int = 0
    elapsed_seconds: float = 0
    messages: Annotated[list[AnyMessage], add_messages]
    answer: str | None = None
    stop_reason: str | None = None

class PlanExecState(BaseModel):
    run_id: str
    trajectory_step: int = 0
    step_count: int = 0
    started_at: float
    elapsed_seconds: float = 0
    stop_reason: str | None = None
    response: AgentResponse | None = None
    messages: Annotated[list[AnyMessage], add_messages]
    plan: list[str] = []
    current_step_num: int = 0
    results: list[str] = []
    replan_count: int = 0
    goal: str = Field("", description="Task main goal.")
    completed: bool = False

### ----------------------------- ### PLANNING ### ---------------------------------- ###
class Plan(BaseModel):
    steps: list[str] = Field(description="List of steps to complete the task.")
    goal: str = Field(description="Task main goal as a self-contained task, with references to the earlier conversation resolved.")
    possible: bool = Field(True, description="If the task cannot be done with the list of tools - False, otherwise - True")

class RePlan(BaseModel):
    action: Literal["continue", "replan", "finish"] = Field(description="continue - go on to the next step; replan - plan must/should be changed; finish - all done and plan can be marked as completed.")
    updated_steps: list[str] | None = Field(None, description="Updated steps (when action == replan)")
    reasoning: str = Field(description="Reasoning behind the decision.")
    final_answer: str | None = Field(None, description="Final answer to the user's task, based on the step results (required when action == finish).")
    confidence: float = Field(0.5, description="Confidence in the final answer, from 0 to 1.", ge=0, le=1)
    sources: list[str] = Field(default_factory=list, description="Tool names the final answer is based on.")

### ----------------------------- ### SEARCH KNOWLEDGE TOOL ### ------------------------------ ###
class SearchKnowledgeRequest(BaseModel):
    """
    Represents the request to the search_knowledge tool.
    """
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., description="The search query.", min_length=1)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value):
        if not any(char.isalpha() for char in value):
            raise ValueError("Query must contain at least one letter.")
        return value

class KnowledgeDocument(BaseModel):
    id: str = Field(..., description="Document id.", min_length=1)
    title: str = Field(..., description="Document title.", min_length=1)
    category: str = Field(..., description="Document category.", min_length=1)
    text: str = Field(..., description="Document text.", min_length=1)

class SearchKnowledgeResponse(BaseModel):
    """
    Represents the response from the search_knowledge tool.
    """
    documents: list[KnowledgeDocument] = Field(..., description="The most relevant documents, best match first.")

### ------------------------------- ### BOOKING TOOLS ### --------------------------------- ###
def validate_full_name(value: str) -> str:
    if len(value.split()) < 2 or not all(part.replace("-", "").replace("'", "").isalpha() for part in value.split()):
        raise ValueError("Full name must contain at least first and last name, letters only.")
    return value

class BookFlightRequest(BaseModel):
    """
    Represents the request to the book_flight tool.
    """
    model_config = ConfigDict(str_strip_whitespace=True)

    passenger_name: str = Field(..., description="Passenger's full name exactly as in the passport.", min_length=1)
    origin: str = Field(..., description="IATA code of the origin airport.", pattern=IATA_PATTERN)
    destination: str = Field(..., description="IATA code of the destination airport.", pattern=IATA_PATTERN)
    datetime_origin: str = Field(..., description="Departure date and time of the chosen flight (YYYY-MM-DDTHH:MM).", pattern=DATETIME_PATTERN)
    company: str = Field(..., description="Airline of the chosen flight.", min_length=1)
    price: float = Field(..., description="Ticket price of the chosen flight.", gt=0)
    currency: Currency = Field(..., description="The price currency.")

    @field_validator("passenger_name")
    @classmethod
    def validate_name(cls, value):
        return validate_full_name(value)

    @field_validator("datetime_origin")
    @classmethod
    def validate_datetime(cls, value):
        try:
            datetime.fromisoformat(value)
        except ValueError:
            raise ValueError("Incorrect date is provided.")
        return value

    @model_validator(mode="after")
    def validate_locations(self):
        if self.origin == self.destination:
            raise ValueError("Origin and destination cannot be the same.")
        return self

class BookAppartmentRequest(BaseModel):
    """
    Represents the request to the book_appartment tool.
    """
    model_config = ConfigDict(str_strip_whitespace=True)

    guest_name: str = Field(..., description="Main guest's full name exactly as in the passport.", min_length=1)
    address: str = Field(..., description="Address of the chosen appartment.", min_length=1)
    date_in: str = Field(..., description="The check-in date (YYYY-MM-DD).", pattern=DATE_PATTERN)
    date_out: str = Field(..., description="The check-out date (YYYY-MM-DD).", pattern=DATE_PATTERN)
    total_price: float = Field(..., description="Total price for the whole stay.", gt=0)
    currency: Currency = Field(..., description="The price currency.")

    @field_validator("guest_name")
    @classmethod
    def validate_name(cls, value):
        return validate_full_name(value)

    @field_validator("date_in", "date_out")
    @classmethod
    def validate_date(cls, value):
        try:
            date.fromisoformat(value)
        except ValueError:
            raise ValueError("Incorrect date is provided.")
        return value

    @model_validator(mode="after")
    def validate_dates(self):
        if self.date_out <= self.date_in:
            raise ValueError("Check-out date must be after check-in date.")
        return self

class BookingResponse(BaseModel):
    """
    Represents the response from the booking tools.
    """
    booking_id: str = Field(..., description="Booking confirmation number.", min_length=1)
    status: Literal["confirmed"] = Field(..., description="Booking status.")
    summary: str = Field(..., description="What exactly was booked.")
    total_price: float = Field(..., description="Charged amount.", gt=0)
    currency: Currency = Field(..., description="Charged currency.")

### -------------------------------- ### HUMAN IN THE LOOP ### -------------------------------- ###
class HumanDecision(BaseModel):
    """
    The human's answer to a risky tool call approval request.
    """
    action: Literal["approve", "reject", "edit"] = Field(..., description="approve - run as is; reject - do not run; edit - run with changed args.")
    reason: str | None = Field(None, description="Why the action was rejected.")
    args: dict | None = Field(None, description="Changed tool args (when action == edit).")

    @model_validator(mode="after")
    def validate_args(self):
        if self.action == "edit" and not self.args:
            raise ValueError("Edit requires changed args.")
        return self
