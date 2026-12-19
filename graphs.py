from langgraph.checkpoint.memory import InMemorySaver

from agent import create_agent, create_react_app

GRAPHS = {
    "Plan-and-Execute": create_agent,
    "ReAct (executor subgraph and standalone agent)": create_react_app,
}

if __name__ == "__main__":
    for title, build in GRAPHS.items():
        print(f"### {title}\n\n```mermaid\n{build(InMemorySaver()).get_graph(xray=True).draw_mermaid()}```\n")
