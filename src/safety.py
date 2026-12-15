import hashlib

MAX_STEPS = 10
TIMEOUT_SECONDS = 120

MAX_PLAN_STEPS = 10
MAX_REPLANS = 3
PLAN_TIMEOUT_SECONDS = 600


class LoopDetector:
    def __init__(self, max_repeats: int = 3):
        self.recent_calls: list[str] = []
        self.max_repeats = max_repeats

    def check(self, tool_name: str, args: dict) -> bool:
        _call_hash = hashlib.md5(
            f"{tool_name}:{sorted(args.items())}".encode()
        ).hexdigest()
        self.recent_calls.append(_call_hash)

        if len(self.recent_calls) >= self.max_repeats:
            _last_n = self.recent_calls[-self.max_repeats:]
            if len(set(_last_n)) == 1:
                return True
        return False


def get_stop_reason(messages: list, step_count: int, elapsed_seconds: float) -> str | None:
    _loop_detector = LoopDetector()
    _calls = [call for m in messages for call in getattr(m, "tool_calls", [])]

    if any(_loop_detector.check(call["name"], call["args"]) for call in _calls):
        return f"the same tool was called with the same arguments {_loop_detector.max_repeats} times in a row"
    if step_count >= MAX_STEPS:
        return f"the limit of {MAX_STEPS} steps was reached"
    if elapsed_seconds >= TIMEOUT_SECONDS:
        return f"the timeout of {TIMEOUT_SECONDS} seconds was exceeded"
    return None


def get_plan_stop_reason(step_count: int, replan_count: int, elapsed_seconds: float) -> str | None:
    if step_count >= MAX_PLAN_STEPS:
        return f"the limit of {MAX_PLAN_STEPS} plan steps was reached"
    if replan_count > MAX_REPLANS:
        return f"the limit of {MAX_REPLANS} replans was exceeded"
    if elapsed_seconds >= PLAN_TIMEOUT_SECONDS:
        return f"the plan timeout of {PLAN_TIMEOUT_SECONDS} seconds was exceeded"
    return None
