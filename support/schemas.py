import json
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, model_validator

MAX_PLAN_STEPS = 4


class ToolRequest(BaseModel):
    """
    Base for tool arguments: unknown fields are rejected, spaces around values are removed.
    """
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class OrderStatusRequest(ToolRequest):
    order_id: str = Field(..., description="Order id, e.g. ORD-12345.", pattern=r"^ORD-[0-9]{5}$")


class RefundRequest(ToolRequest):
    order_id: str = Field(..., description="Order id, e.g. ORD-12345.", pattern=r"^ORD-[0-9]{5}$")
    reason: str = Field(..., description="Why the customer wants a refund.", min_length=5, max_length=300)


class PaymentRequest(ToolRequest):
    payment_id: str = Field(..., description="Payment id, e.g. PAY-12345.", pattern=r"^PAY-[0-9]{5}$")


class FaqRequest(ToolRequest):
    query: str = Field(..., description="Question for the FAQ knowledge base.", min_length=3, max_length=300)


TOOL_REQUESTS: dict[str, type[ToolRequest]] = {
    "check_order_status": OrderStatusRequest,
    "process_refund": RefundRequest,
    "check_payment": PaymentRequest,
    "search_faq": FaqRequest,
}


def lower_case(value):
    """
    Structured outputs do not guarantee the capitalization of enum values.
    """
    return value.strip().lower() if isinstance(value, str) else value


LowerCase = BeforeValidator(lower_case)


class RouteDecision(BaseModel):
    """
    The supervisor's choice of the agent that handles the customer's message.
    """
    reasoning: str = Field(..., description="Why this agent fits, in one short sentence.")
    action: Annotated[Literal["orders", "billing", "tech", "researcher", "general"], LowerCase] = Field(
        ..., description="The agent that handles the message.",
    )


class Plan(BaseModel):
    """
    The planner's decision: steps to do, or a question to the customer.
    """
    goal: str = Field(..., description="What the customer wants, as a self-contained task with the order or payment id if it is known.")
    steps: list[str] = Field(..., description=f"Steps to do, at most {MAX_PLAN_STEPS}. Empty only when reply is set.")
    reply: str | None = Field(..., description="A question to the customer when the work cannot start without an answer, otherwise null.")

    @model_validator(mode="after")
    def validate_plan(self):
        if not self.steps and not self.reply:
            raise ValueError("A plan needs steps or a question to the customer.")
        if len(self.steps) > MAX_PLAN_STEPS:
            raise ValueError(f"A plan can have at most {MAX_PLAN_STEPS} steps.")
        return self


class RePlan(BaseModel):
    """
    The replanner's decision after a step. The fields are flat, because a small model can return nested models as strings.
    """
    reasoning: str = Field(..., description="Why this action fits, in one short sentence.")
    action: Annotated[Literal["continue", "replan", "finish"], LowerCase] = Field(..., description="What to do next.")
    steps: list[str] = Field(..., description=f"For replan: only the steps still to do, at most {MAX_PLAN_STEPS}. Otherwise empty.")
    final_answer: str | None = Field(..., description="For finish: the reply to the customer. Otherwise null.")

    @model_validator(mode="after")
    def validate_action(self):
        if self.action == "replan" and not 0 < len(self.steps) <= MAX_PLAN_STEPS:
            raise ValueError(f"Replan needs 1-{MAX_PLAN_STEPS} steps.")
        if self.action == "finish" and not self.final_answer:
            raise ValueError("Finish needs a final answer.")
        return self


class HumanDecision(BaseModel):
    """
    The operator's answer to an approval request for a risky tool call.
    """
    action: Literal["approve", "reject", "edit"] = Field(..., description="approve - run as is; reject - do not run; edit - run with changed args.")
    reason: str | None = Field(None, description="Why the action was rejected.")
    args: dict | None = Field(None, description="Changed tool args (when action == edit).")

    @model_validator(mode="after")
    def validate_args(self):
        if self.action == "edit" and not self.args:
            raise ValueError("Edit requires changed args.")
        return self


def success_json(tool_name: str, data) -> str:
    return json.dumps({"status": "success", "tool_name": tool_name, "data": data}, ensure_ascii=False)


def error_json(tool_name: str, message: str) -> str:
    return json.dumps({"status": "error", "tool_name": tool_name, "error": message}, ensure_ascii=False)


def validation_message(error: ValidationError) -> str:
    return "Invalid arguments: " + "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'value'}: {item['msg']}" for item in error.errors()
    )
