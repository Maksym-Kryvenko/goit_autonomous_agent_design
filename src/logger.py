from datetime import datetime, timezone
import json
from langgraph.types import Command
import dataclasses
import functools
from pathlib import Path
import time


class TrajectoryLogger:
    def __init__(self):
        self.start_time = time.monotonic()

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
        async def wrapper(state):
            started = time.monotonic()
            result = await node(state)
            duration = time.monotonic() - started
            step_num = state.trajectory_step + 1
            tracking = {"trajectory_step": step_num, "elapsed_seconds": state.elapsed_seconds + duration}
            if isinstance(result, Command):
                messages = (result.update or {}).get("messages", [])
                result = dataclasses.replace(result, update={**(result.update or {}), **tracking})
            else:
                messages = result.get("messages", [])
                result = {**result, **tracking}
            self.log_step(
                run_id=state.run_id,
                step_num=step_num,
                node=node_name,
                input_data=str(state.messages[-1]),
                output_data=str(result),
                tool_calls=[call for m in messages for call in getattr(m, "tool_calls", [])],
                duration_ms=int(duration * 1000),
            )
            return result
        return wrapper
