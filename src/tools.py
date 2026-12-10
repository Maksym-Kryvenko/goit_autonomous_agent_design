from langchain.tools import tool
from schemas import (
    SearchWebResponse, SearchWebRequest, GetWeatherRequest, GetWeatherResponse, FindAppartmentsRequest, FindAppartmentsResponse, FindFlightsRequest, FindFlightsResponse, ToolResponse
    )

@tool(args_schema=SearchWebRequest)
def search_web(query: str) -> ToolResponse[SearchWebResponse]:
    pass

@tool(args_schema=GetWeatherRequest)
def get_weather(date: str, location: str) -> ToolResponse[GetWeatherResponse]:
    pass

@tool(args_schema=FindAppartmentsRequest)
def find_appartments(location: str, min_price: float, max_price: float) -> ToolResponse[FindAppartmentsResponse]:
    pass

@tool(args_schema=FindFlightsRequest)
def find_flights(origin: str, destination: str, departure_date: str, return_date: str) -> ToolResponse[FindFlightsResponse]:
    pass