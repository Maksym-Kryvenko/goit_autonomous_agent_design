from datetime import date
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from tools import (
    search_web,
    get_weather,
    find_appartments,
    find_flights
)
from schemas import AgentResponse

load_dotenv()

### Agent State
class AgentState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int = 0
    response: AgentResponse | None = None

def create_agent():
    ### LLM
    model = ChatAnthropic(model="claude-haiku-5-5")

    tools = [search_web, get_weather, find_appartments, find_flights]
    model_w_tools = model.bind_tools(tools)
    formatter = model.with_structured_output(AgentResponse)

    ### Agent node
    def agent_node(state: AgentState) -> dict:
        system = SystemMessage(content=f"You are a travel assistant. Today is {date.today()}.")
        response = model_w_tools.invoke([system, *state.messages])
        return {
            "messages": [response],
            "step_count": state.step_count + 1
        }

    ### Router
    def to_continue(state: AgentState) -> Literal["tools", "formatter"]:
        return "tools" if state.messages[-1].tool_calls else "formatter"

    ### Output formatter node
    def formatter_node(state: AgentState) -> dict:
        request = HumanMessage(content="Return your final answer in the required structure.")
        return {"response": formatter.invoke([*state.messages, request])}

    ### Graph
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("formatter", formatter_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", to_continue)
    graph.add_edge("tools", "agent")
    graph.add_edge("formatter", END)

    app = graph.compile()
    return app

def invoke_agent(query: str, agent_app):
    _res = agent_app.invoke({
        "messages": [HumanMessage(content=query)]
    })

    return {
        "response": _res["response"],
        "steps": _res["step_count"]
    }
