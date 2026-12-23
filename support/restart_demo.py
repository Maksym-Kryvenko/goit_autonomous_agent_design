"""
Persistence demo: one conversation in three processes, and the second one is killed while a refund waits for approval.

uv run python -m support.restart_demo        (paid API calls)

The refund goes to a temporary database, so the demo can be repeated. The conversation stays in agent_state/agent_state.db.
"""
import asyncio
import os
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRANSCRIPT = ROOT / "results" / "restart_demo.txt"
APPROVAL_PROMPT = "approve / reject / edit?"
PROCESS_TIMEOUT_SECONDS = 180


async def run_process(command: list[str], env: dict[str, str], answer: str | None = None, kill_at: str | None = None) -> tuple[str, int]:
    """
    Run a command and return its output and exit code. With kill_at, kill it with SIGKILL as soon as that text appears.
    """
    process = await asyncio.create_subprocess_exec(
        *command, cwd=ROOT, env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    _output = b""
    try:
        async with asyncio.timeout(PROCESS_TIMEOUT_SECONDS):
            if answer:
                process.stdin.write(f"{answer}\n".encode())
                await process.stdin.drain()
            while _chunk := await process.stdout.read(1024):
                _output += _chunk
                if kill_at and kill_at.encode() in _output:
                    process.kill()
                    break
            await process.wait()
    finally:
        if process.returncode is None:
            process.kill()
    return _output.decode(errors="replace").strip(), process.returncode


async def main() -> None:
    thread_id = f"demo-restart-{uuid.uuid4().hex[:6]}"
    lines: list[str] = []

    def show(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    with tempfile.TemporaryDirectory() as folder:
        env = {**os.environ, "SUPPORT_REFUNDS_DB": str(Path(folder) / "refunds.db"), "PYTHONUNBUFFERED": "1"}
        steps = [
            ("Process 1: the customer writes about a late order", ["Замовлення ORD-12345 не прийшло вчасно, я хочу повернення"], {}),
            ("Process 2: the customer chooses a refund, and the process is killed at the approval", ["Обираю повернення коштів"], {"kill_at": APPROVAL_PROMPT}),
            ("Process 3: a new process continues from the saved state, and the operator approves", [], {"answer": "approve"}),
        ]
        for title, query, options in steps:
            output, code = await run_process([sys.executable, "-m", "support.main", *query, "--thread-id", thread_id], env, **options)
            shown = " ".join(["$ uv run python -m support.main", *(f'"{text}"' for text in query), "--thread-id", thread_id])
            show(f"\n=== {title} ===\n{shown}\n{output}\n[exit code: {code}]")
            if "kill_at" in options and APPROVAL_PROMPT not in output:
                sys.exit("\nThe run did not reach the approval, so there was nothing to interrupt. Start the demo again.")

    TRANSCRIPT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"\nSaved to {TRANSCRIPT.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
