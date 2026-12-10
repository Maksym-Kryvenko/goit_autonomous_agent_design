from agent import create_agent, invoke_agent


agent = create_agent()
print(invoke_agent(query="What is the weather for tommorow in Warsaw?", agent_app=agent))
