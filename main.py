import argparse
import json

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


def ask_decision(request: dict) -> dict:
    print(f"\n{request['message']}")
    action = input("approve / reject / edit? ").strip().lower()
    if action == "reject":
        return {"action": "reject", "reason": input("Reason: ").strip()}
    if action == "edit":
        return {"action": "edit", "args": json.loads(input("Changed args as JSON: "))}
    return {"action": action}


app = create_agent()
result = invoke_agent(query=args.query, agent_app=app, thread_id=args.thread_id)
while result["interrupt"]:
    result = invoke_agent(
        query=args.query,
        agent_app=app,
        thread_id=result["thread_id"],
        resume=ask_decision(result["interrupt"]),
    )

print(result["response"].answer)
print(f"Steps: {result['steps']}, stop reason: {result['stop_reason']}")
