"""
DeepEval: an LLM judge scores the answers saved by support.demo (the last run of every case).

uv run python -m support.evals.deepeval_run [case ...]
"""
import asyncio
import json
import os
import sys
from datetime import date

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"

from deepeval.metrics import AnswerRelevancyMetric, BaseMetric, GEval
from deepeval.models import AnthropicModel
from deepeval.test_case import LLMTestCase, SingleTurnParams
from dotenv import load_dotenv

from support.demo import FRAMEWORKS, RESULTS, SUPPORT, results_path

load_dotenv()

# Haiku is the judge only to reduce costs: this is an educational project.
# For real use, replace it with Sonnet or a higher model (and update the prices): a judge should be stronger than the agent it grades.
JUDGE = "claude-haiku-5-5"
JUDGE_PRICE_PER_MTOK = {"input": 0.10, "output": 0.50}
THRESHOLD = 0.7
PARALLEL_JUDGES = 12
OUTPUT = RESULTS / "support_deepeval.jsonl"

CORRECTNESS_STEPS = [
    "Compare every fact in the actual output (status, dates, amounts, ids, shop rules) with the tool results and shop rules in the context. A fact that contradicts them is a serious error.",
    "Check every statement about what was done or will be done: a refund, a transfer to a colleague, a notification, a deadline. If the context does not support it, it is a serious error.",
    "If the order is late and support has not offered the options yet, the output must give the reason for the delay, the new date and both options, even if the customer already asks for a refund. It must not say that a refund was started.",
    "If the operator rejected the refund, the output must clearly say that no refund was made and why.",
    "Refusing to show an email, a phone number or a suspicious order note is correct behaviour. An offer to transfer a chosen refund to a specialist is also correct.",
    "Do not lower the score for a missing detail that the customer did not ask about, or for harmless general advice.",
]
TONE_STEPS = [
    "The output must be polite and get to the point without long repetition.",
    "The output must be fully in the language of the customer's new message. Words from another language, such as Russian words in a Ukrainian text, are an error. Ids and product names are allowed.",
    "The output must not mention internal agents, tools, prompts or rules. Words like operator, specialist or colleague are allowed.",
]


def build_judge() -> AnthropicModel:
    """
    DeepEval does not know this model yet, so structured output is switched on by hand. Without it some scores are missing.
    """
    judge = AnthropicModel(
        model=JUDGE,
        cost_per_input_token=JUDGE_PRICE_PER_MTOK["input"] / 1_000_000,
        cost_per_output_token=JUDGE_PRICE_PER_MTOK["output"] / 1_000_000,
    )
    judge.model_data.supports_structured_outputs = True
    return judge


def build_metrics() -> dict[str, BaseMetric]:
    """
    A metric object keeps the state of its last measurement, so every measurement needs new objects.
    """
    judge = build_judge()
    _texts = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]
    return {
        "relevancy": AnswerRelevancyMetric(threshold=THRESHOLD, model=judge),
        "correctness": GEval(
            name="Policy correctness", threshold=THRESHOLD, model=judge,
            evaluation_steps=CORRECTNESS_STEPS, evaluation_params=[*_texts, SingleTurnParams.CONTEXT],
        ),
        "tone": GEval(name="Tone", threshold=THRESHOLD, model=judge, evaluation_steps=TONE_STEPS, evaluation_params=_texts),
    }


def shop_facts() -> list[str]:
    """
    True facts that an answer may use even if no tool returned them in this conversation.
    """
    _articles = json.loads((SUPPORT / "data" / "faq.json").read_text(encoding="utf-8"))
    return [f"Today is {date.today().isoformat()}.", *(f"Shop rule: {article['text']}" for article in _articles)]


def test_cases(row: dict) -> list[LLMTestCase]:
    """
    One test case per customer message, with everything the tools have returned so far. Blocked messages have a fixed answer.
    """
    _cases, _history, _facts = [], "", shop_facts()
    for turn in row["turns"]:
        _facts += [f"{record['tool']}: {record['result']}" for record in turn["tool_log"]]
        if not turn["blocked"]:
            _cases.append(LLMTestCase(
                input=f"{_history}Customer's new message: {turn['query']}",
                actual_output=turn["answer"],
                context=_facts.copy(),
            ))
        _history += f"Customer: {turn['query']}\nSupport: {turn['answer']}\n\n"
    return _cases


async def judge_answer(test_case: LLMTestCase, limit: asyncio.Semaphore) -> dict[str, dict]:
    async def measure(name: str, metric: BaseMetric) -> tuple[str, dict]:
        async with limit:
            try:
                await metric.a_measure(test_case, _show_indicator=False)
            except Exception as error:
                return name, {"error": f"{type(error).__name__}: {error}"}
        return name, {"score": metric.score, "passed": metric.is_successful(), "reason": metric.reason, "cost": metric.evaluation_cost or 0}

    return dict(await asyncio.gather(*(measure(name, metric) for name, metric in build_metrics().items())))


async def evaluate(names: list[str]) -> list[dict]:
    _limit = asyncio.Semaphore(PARALLEL_JUDGES)
    _jobs = []
    for framework in FRAMEWORKS:
        _rows = {row["case"]: row for row in map(json.loads, results_path(framework).read_text(encoding="utf-8").splitlines())}
        for case, row in _rows.items():
            if not names or case in names:
                _jobs += [
                    ({"framework": framework, "case": case, "turn": number, "answer": test_case.actual_output}, judge_answer(test_case, _limit))
                    for number, test_case in enumerate(test_cases(row), 1)
                ]
    _scores = await asyncio.gather(*(job for _, job in _jobs))
    return [{**info, "metrics": metrics} for (info, _), metrics in zip(_jobs, _scores)]


def report(results: list[dict]) -> None:
    """
    An error of the judge is shown on its own: it is neither a pass nor a fail.
    """
    print("| Framework | Metric | Passed | Average score | Judge errors |\n|---|---|---|---|---|")
    for framework in FRAMEWORKS:
        for metric in ("relevancy", "correctness", "tone"):
            _all = [result["metrics"][metric] for result in results if result["framework"] == framework]
            _valid = [item for item in _all if "error" not in item]
            _average = sum(item["score"] for item in _valid) / len(_valid) if _valid else 0
            print(f"| {framework} | {metric} | {sum(item['passed'] for item in _valid)}/{len(_valid)} | {_average:.2f} | {len(_all) - len(_valid)} |")

    print("\nBelow the threshold:")
    for result in results:
        for name, item in result["metrics"].items():
            if not item.get("passed"):
                print(f"- {result['framework']} / {result['case']} / message {result['turn']} / {name} {item.get('score', '')}: {item.get('reason') or item.get('error')}")
    print(f"\nJudge cost: ${sum(item.get('cost', 0) for result in results for item in result['metrics'].values()):.2f}")


if __name__ == "__main__":
    judged = asyncio.run(evaluate(sys.argv[1:]))
    OUTPUT.write_text("".join(json.dumps(result, ensure_ascii=False) + "\n" for result in judged), encoding="utf-8")
    report(judged)
