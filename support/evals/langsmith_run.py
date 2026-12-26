"""
LangSmith evals with code checks only: every run is saved as an experiment on the same dataset.

uv run python -m support.evals.langsmith_run langgraph [case ...]
uv run --project support/crew python -m support.evals.langsmith_run crewai [case ...]
"""
import asyncio
import json
import sys

from dotenv import load_dotenv
from langsmith import Client, aevaluate
from langsmith.schemas import Example

from support.demo import CASES, FRAMEWORKS, checks, run_case
from support.observability import tracing_client

load_dotenv()

DATASET = "support-cases"


def sync_dataset(client: Client) -> list[Example]:
    """
    Upload new cases and update changed ones, so cases.json stays the only place to edit.
    """
    if not client.has_dataset(dataset_name=DATASET):
        client.create_dataset(DATASET, description="Conversations for the e-commerce support agents.")
    _saved = {example.inputs["id"]: example for example in client.list_examples(dataset_name=DATASET)}
    for case in json.loads(CASES.read_text(encoding="utf-8")):
        _inputs, _expected = {key: value for key, value in case.items() if key != "expected"}, case["expected"]
        _example = _saved.get(case["id"])
        if _example is None:
            client.create_example(inputs=_inputs, outputs=_expected, dataset_name=DATASET)
        elif (_example.inputs, _example.outputs) != (_inputs, _expected):
            client.update_example(_example.id, inputs=_inputs, outputs=_expected)
    return list(client.list_examples(dataset_name=DATASET))


def build_code_checks(framework: str):
    def code_checks(outputs: dict, reference_outputs: dict) -> dict:
        """
        One evaluator that returns several scores. An LLM judge would be one more function like this one.
        """
        _checks = checks(reference_outputs, outputs["turns"], outputs["refunds"], framework)
        return {"results": [{"key": name.replace(" ", "_"), "score": passed} for name, passed in _checks.items()]}
    return code_checks


async def main(framework: str, names: list[str]) -> None:
    client = tracing_client()
    if client is None:
        sys.exit("Set LANGSMITH_TRACING=true: an experiment needs LangSmith.")

    async def target(inputs: dict) -> dict:
        _turns, _refunds = await run_case(framework, inputs)
        return {"turns": _turns, "refunds": _refunds}

    _examples = [example for example in sync_dataset(client) if not names or example.inputs["id"] in names]
    results = await aevaluate(
        target, data=_examples, evaluators=[build_code_checks(framework)], experiment_prefix=framework,
        metadata={"framework": framework}, max_concurrency=1, client=client,
    )
    async for row in results:
        _failed = [score.key for score in row["evaluation_results"]["results"] if not score.score]
        _error = row["run"].error
        print(f"{row['example'].inputs['id']}: {'ERROR ' + _error[:200] if _error else 'FAILED ' + ', '.join(_failed) if _failed else 'passed'}")
    client.flush()


if __name__ == "__main__":
    if sys.argv[1:2] and sys.argv[1] in FRAMEWORKS:
        asyncio.run(main(sys.argv[1], sys.argv[2:]))
    else:
        sys.exit(__doc__)
