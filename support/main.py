"""
CLI of the LangGraph version: uv run python -m support.main ["question"] [--thread-id ID] [--graph]
"""
import argparse
import asyncio
import json
import uuid

from support.app import SupportApp, open_support


def ask_operator(request: dict) -> dict:
    print(
        f"\n--- OPERATOR: approve {request['tool']}? ---\n"
        f"Order: {request['args']['order_id']} ({request['order_status']}, already refunded: {request['already_refunded']})\n"
        f"Amount: {request['amount']} {request['currency']}\n"
        f"Reason: {request['args']['reason']}"
    )
    action = input("approve / reject / edit? ").strip().lower()
    if action == "reject":
        return {"action": "reject", "reason": input("Reason: ").strip()}
    if action == "edit":
        return {"action": "edit", "args": {"reason": input("New refund reason: ").strip()}}
    return {"action": action}


async def answer(app: SupportApp, query: str | None, thread_id: str) -> None:
    if query and await app.is_waiting(thread_id):
        print("This conversation waits for the operator's decision, so the new message was not sent. Send it again after the decision.")
        query = None
    result = await app.ask(query, thread_id)
    while result["interrupt"]:
        result = await app.ask(None, thread_id, resume=ask_operator(result["interrupt"]))
    print(f"\n{result['answer']}\n")
    print(f"[route: {' -> '.join(result['route']) or 'blocked: ' + ', '.join(result['blocked'])}; "
          f"tools: {json.dumps([record['tool'] for record in result['tool_log']])}; usage: {result['usage']}]")


async def main() -> None:
    parser = argparse.ArgumentParser(description="E-commerce support agents. Without a question it starts a chat.")
    parser.add_argument("query", nargs="?", help="The customer's message.")
    parser.add_argument("--thread-id", default=None, help="Reuse it to continue a conversation or a pending approval.")
    parser.add_argument("--graph", action="store_true", help="Print the mermaid diagram and exit.")
    args = parser.parse_args()
    thread_id = args.thread_id or str(uuid.uuid4())

    async with open_support() as app:
        if args.graph:
            print(app.graph.get_graph().draw_mermaid())
            return
        print(f"Thread: {thread_id}")
        try:
            if args.query or await app.is_waiting(thread_id):
                await answer(app, args.query, thread_id)
                return
            while (query := input("\nCustomer (empty line to exit): ").strip()):
                await answer(app, query, thread_id)
        except EOFError:
            print(f"\nStopped. The state is saved; continue with: uv run python -m support.main --thread-id {thread_id}")


if __name__ == "__main__":
    asyncio.run(main())
