import argparse
import asyncio
import json
import sys
import uuid

import safety
from agent import describe_thread, invoke_agent, invoke_react, open_agent

parser = argparse.ArgumentParser(description="Plan-and-Execute travel agent (or a plain ReAct agent with --react).")
parser.add_argument("query", nargs="?", help="User request. Not needed when resuming an unfinished thread.")
parser.add_argument("--thread-id", type=str, default=None, help="Session id: reuse it to continue or resume a session.")
parser.add_argument("--pause-after-step", action="store_true", help="Stop after the first executed step (state stays saved).")
parser.add_argument("--show-state", action="store_true", help="Print the saved state of --thread-id and exit.")
parser.add_argument("--react", action="store_true", help="Run the standalone ReAct agent instead of Plan-and-Execute.")
parser.add_argument("--max-steps", type=int, default=safety.MAX_STEPS, help="ReAct LLM calls per run (per plan step).")
parser.add_argument("--timeout", type=int, default=safety.TIMEOUT_SECONDS, help="ReAct active seconds per run (per plan step).")
args = parser.parse_args()
if args.react and (args.pause_after_step or args.show_state):
    parser.error("--pause-after-step and --show-state work only with Plan-and-Execute")

safety.MAX_STEPS = args.max_steps
safety.TIMEOUT_SECONDS = args.timeout


def print_state(state: dict) -> None:
    print(f"Thread: {state['thread_id']}")
    print(f"Questions: {state['questions']}")
    print(f"Goal: {state['goal']}")
    print(f"Plan ({state['current_step_num']}/{len(state['plan'])} steps done):")
    for i, step in enumerate(state["plan"], start=1):
        print(f"  {'x' if i <= state['current_step_num'] else ' '} {i}. {step}")
    print("Results so far:")
    for result in state["results"]:
        print(f"  - {result[:200]}")
    print(f"Next node: {state['next'] or 'none (finished)'}; waiting for approval: {state['waiting_for_approval']}")


def ask_decision(request: dict) -> dict:
    print(f"\n{request['message']}")
    action = input("approve / reject / edit? ").strip().lower()
    if action == "reject":
        return {"action": "reject", "reason": input("Reason: ").strip()}
    if action == "edit":
        return {"action": "edit", "args": json.loads(input("Changed args as JSON: "))}
    return {"action": action}


async def run_react(thread_id: str) -> int:
    async with open_agent(react=True) as app:
        try:
            result = await invoke_react(args.query, app, thread_id=thread_id)
        except ValueError as error:
            parser.error(str(error))
        while result["interrupt"]:
            result = await invoke_react(args.query, app, thread_id=thread_id, resume=ask_decision(result["interrupt"]))

    print(result["answer"])
    print(f"\nSteps: {result['steps']}, tools: {[call['name'] for call in result['tool_calls']]}, "
          f"stop reason: {result['stop_reason']}")
    return 0


async def main(thread_id: str) -> int:
    async with open_agent() as app:
        saved = await describe_thread(app, thread_id)

        if args.show_state:
            print_state(saved) if saved["exists"] else print(f"Thread {thread_id} has no saved state.")
            return 0

        if saved["next"]:
            print("Resuming an unfinished run from the saved state:")
            print_state(saved)
        elif not args.query:
            parser.error("a query is required to start a new run")
        else:
            print(f"Thread: {thread_id}\n")

        result = await invoke_agent(args.query, app, thread_id=thread_id, pause_after_step=args.pause_after_step)
        while result["interrupt"]:
            result = await invoke_agent(args.query, app, thread_id=thread_id, resume=ask_decision(result["interrupt"]))

        if result["paused"]:
            print_state(await describe_thread(app, thread_id))
            print(f"\nPaused. Resume with: uv run python travel_planner/main.py --thread-id {thread_id}")
            return 0

    print(result["response"].answer)
    print(f"\nSteps: {result['steps']}, replans: {result['replans']}, "
          f"tools: {[call['name'] for call in result['tool_calls']]}, stop reason: {result['stop_reason']}")
    return 0


thread_id = args.thread_id or str(uuid.uuid4())
try:
    sys.exit(asyncio.run(run_react(thread_id) if args.react else main(thread_id)))
except KeyboardInterrupt:
    print(f"\nStopped. The state is saved; resume with: uv run python travel_planner/main.py --thread-id {thread_id}")
    sys.exit(130)
