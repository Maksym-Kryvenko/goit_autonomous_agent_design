import hashlib
import time

MAX_STEPS = 10
TIMEOUT_SECONDS = 60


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


def get_stop_reason(messages: list, step_count: int, started_at: float) -> str | None:
    _loop_detector = LoopDetector()
    _calls = [call for m in messages for call in getattr(m, "tool_calls", [])]

    if any(_loop_detector.check(call["name"], call["args"]) for call in _calls):
        return f"the same tool was called with the same arguments {_loop_detector.max_repeats} times in a row"
    if step_count >= MAX_STEPS:
        return f"the limit of {MAX_STEPS} steps was reached"
    if time.monotonic() - started_at >= TIMEOUT_SECONDS:
        return f"the timeout of {TIMEOUT_SECONDS} seconds was exceeded"
    return None
