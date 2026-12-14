import argparse

import safety
from agent import create_agent, invoke_agent

parser = argparse.ArgumentParser()
parser.add_argument("query", nargs="?", default="What is the weather tomorrow in Warsaw?")
parser.add_argument("--max-steps", type=int, default=safety.MAX_STEPS)
parser.add_argument("--timeout", type=int, default=safety.TIMEOUT_SECONDS)
parser.add_argument("--thread-id", type=str, default=None)
args = parser.parse_args()

safety.MAX_STEPS = args.max_steps
safety.TIMEOUT_SECONDS = args.timeout

result = invoke_agent(query=args.query, agent_app=create_agent(), thread_id=args.thread_id)
print(result["response"].answer)
print(f"Steps: {result['steps']}, stop reason: {result['stop_reason']}")