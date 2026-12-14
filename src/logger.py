from collections import Counter
from datetime import datetime, timezone
import json
from langgraph.types import Command
import functools
from pathlib import Path
import time


class TrajectoryLogger:
    def __init__(self):
        self.start_time = time.monotonic()
        self.step_nums = Counter()

    def log_step(self, run_id: str, step_num: int, node: str,
                 input_data: str, output_data: str, 
                 duration_ms: int, tool_calls: list = None,
                 filepath: str = "data/trajectory.jsonl"):
        _path = Path(filepath)
        _path.touch(mode=0o666, exist_ok=True)

        with open(_path, "a", encoding="utf-8") as _f:
            _step = json.dumps({
                'run_id': run_id,
                'step': step_num,
                'node': node,
                'input': input_data[:500],
                'output': output_data[:500],
                'tool_calls': tool_calls or [],
                'timestamp': datetime.now(tz=timezone.utc).isoformat(),
                'duration_ms': duration_ms,
            }, ensure_ascii=False)
            _f.write(_step + "\n")

    def wrap(self, node_name: str, node):
        @functools.wraps(node)
        def wrapper(state):
            started = time.monotonic()
            result = node(state)
            if isinstance(result, Command):
                messages = (result.update or {}).get("messages", [])
            else:
                messages = result.get("messages", [])
            self.step_nums[state.run_id] += 1
            self.log_step(
                run_id=state.run_id,
                step_num=self.step_nums[state.run_id],
                node=node_name,
                input_data=str(state.messages[-1]),
                output_data=str(result),
                tool_calls=[call for m in messages for call in getattr(m, "tool_calls", [])],
                duration_ms=int((time.monotonic() - started) * 1000),
            )
            return result
        return wrapper
