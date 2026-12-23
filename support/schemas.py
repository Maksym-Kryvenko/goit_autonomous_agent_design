import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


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


class RouteDecision(BaseModel):
    """
    The supervisor's choice of the agent that handles the customer's message.
    """
    reasoning: str = Field(..., description="Why this agent fits, in one short sentence.")
    action: Literal["orders", "billing", "tech", "researcher", "general"] = Field(..., description="The agent that handles the message.")

    @field_validator("action", mode="before")
    @classmethod
    def lower_case(cls, value):
        """
        Structured outputs do not guarantee the capitalization of enum values.
        """
        return value.strip().lower() if isinstance(value, str) else value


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
