"""
Operator approval of risky tools, shared by both implementations. Framework-free, like the guardrails.
"""
import json

from pydantic import ValidationError

from support.guardrails import check_tool_call
from support.schemas import HumanDecision

EDITABLE_ARGS = {"reason"}


def action_key(tool: str, args: dict) -> str:
    """
    Identifies a risky action. Editable arguments are left out: a new reason does not make a new action.
    """
    return json.dumps([tool, {key: value for key, value in args.items() if key not in EDITABLE_ARGS}], sort_keys=True)


def not_needed(order: dict) -> str | None:
    """
    An order is refunded only once, so the operator is not asked again. The text tells the agent what is true now.
    """
    if not order["refunded"]:
        return None
    return f"Order {order['order_id']} is already refunded, refund number {order['refund_id']}. Nothing new was done and nothing more is needed."


def approval_request(tool: str, args: dict, order: dict) -> dict:
    """
    What the operator sees. The amount and status come from the order, not from the model.
    """
    return {
        "tool": tool,
        "args": args,
        "amount": order["total"],
        "currency": order["currency"],
        "order_status": order["status"],
        "already_refunded": order["refunded"],
        "options": ["approve", "reject", "edit"],
        "editable_args": sorted(EDITABLE_ARGS),
    }


def apply_decision(agent: str, tool: str, args: dict, answer) -> tuple[dict, str | None]:
    """
    Returns the arguments to run with, and the reason not to run (None means approved). An unclear answer is a rejection.
    """
    try:
        _decision = HumanDecision.model_validate(answer)
    except ValidationError:
        _decision = HumanDecision(action="reject", reason="the decision was unclear")

    if _decision.action == "reject":
        return args, f"Rejected by the operator: {_decision.reason or 'no reason given'}. The refund was NOT made."
    if _decision.action == "edit":
        _edited = {**args, **_decision.args}
        _invalid = check_tool_call(agent, tool, _edited)
        if not set(_decision.args) <= EDITABLE_ARGS:
            _invalid = f"Only these arguments can be edited: {', '.join(sorted(EDITABLE_ARGS))}."
        if _invalid:
            return args, f"The operator's edit is not valid: {_invalid} The refund was NOT made."
        return _edited, None
    return args, None


def ask_operator(request: dict) -> dict:
    """
    Ask for the decision in the console.
    """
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
