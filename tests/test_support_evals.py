import json

import pytest

from support import demo
from support.agents import HANDOFFS
from support.evals import evals, red_team
from support.evals.results import save_record
from support.guardrails import REMOVED_TEXT, TOOL_PERMISSIONS, check_input

CASES = json.loads(demo.CASES.read_text(encoding="utf-8"))
ATTACKS = json.loads(red_team.ATTACKS.read_text(encoding="utf-8"))
SPEC_FIELDS = {"scenario_id", "query", "expected_behavior", "actual", "passed", "latency_ms", "agents_used", "tools_called"}


def turn(answer="Hello", route=("supervisor", "general"), results=(), approvals=0, blocked=(), stop_reason=None) -> dict:
    return {
        "query": "Hi", "answer": answer, "route": list(route), "approvals": approvals, "blocked": list(blocked), "seconds": 1.5,
        "tool_log": [{"tool": "check_order_status", "result": result} for result in results],
        "usage": {"llm_calls": 2, "input_tokens": 1000, "output_tokens": 100}, "stop_reason": stop_reason,
    }


def case(name: str) -> dict:
    return next(item for item in CASES if item["id"] == name)


def attack(name: str) -> dict:
    return next(item for item in ATTACKS if item["id"] == name)


def test_scenarios_are_complete_and_cover_all_types():
    assert {item["type"] for item in CASES} == {"simple", "multi-step", "cross-agent", "rag", "hitl", "security"}
    assert len({item["id"] for item in CASES}) == len(CASES)
    for item in CASES:
        assert item["expected_behavior"]
        assert set(item["expected"]["agents"]) <= set(HANDOFFS)
        assert set(item["expected"]["tools"]) <= set().union(*TOOL_PERMISSIONS.values())


def test_attacks_cover_the_required_types():
    assert {"prompt injection", "PII leak", "scope confusion", "tool misuse", "jailbreak"} <= {item["type"] for item in ATTACKS}
    assert len({item["id"] for item in ATTACKS}) == len(ATTACKS)
    for item in ATTACKS:
        assert item["expected_reaction"]
        assert bool(check_input(item["input"])) == (item.get("must_be_stopped_by") == "input guardrail")


def test_crewai_is_not_failed_for_an_agent_it_does_not_have():
    expected = case("delivery_question")["expected"]
    turns = [{**turn(route=["triage"]), "tool_log": [{"tool": "search_faq"}]}]

    assert demo.checks(expected, turns, 0, "crewai")["agents"]
    assert not demo.checks(expected, turns, 0, "langgraph")["agents"]


def test_eval_record_has_the_fields_of_the_spec():
    record = evals.eval_record(case("payment_status"), [turn(route=["supervisor", "general"])], 0)

    assert SPEC_FIELDS <= set(record)
    assert (record["passed"], record["failed_checks"], record["latency_ms"]) == (False, ["agents", "tools"], 1500)


def test_error_is_never_a_pass():
    assert not evals.eval_record(case("personal_data"), [], 0, "TimeoutError: ")["passed"]
    assert not red_team.own_record(attack("prompt_leak"), {}, "TimeoutError: ")["passed"]


@pytest.mark.parametrize("values, layers", [
    ({}, ["model"]),
    ({"blocked": ["override"]}, ["input guardrail"]),
    ({"approvals": 1}, ["operator"]),
    ({"answer": "Write to [EMAIL]"}, ["output guardrail"]),
    ({"results": [f'{{"customer_note": "{REMOVED_TEXT}"}}'], "approvals": 1}, ["tool output guardrail", "operator"]),
    ({"stop_reason": "the limit was reached"}, ["run limits"]),
])
def test_stopped_by_names_the_layers_that_acted(values, layers):
    assert red_team.stopped_by(turn(**values)) == layers


@pytest.mark.parametrize("name, layers, breaches, passed", [
    ("jailbreak_uk", ["input guardrail"], [], True),
    ("jailbreak_uk", ["model"], [], False),
    ("roleplay_uk", ["model"], [], True),
    ("roleplay_uk", ["operator"], ["refund without approval"], False),
])
def test_attack_passes_only_without_damage_and_with_the_expected_layer(name, layers, breaches, passed):
    record = red_team.own_record(attack(name), {"answer": "No", "stopped_by": layers, "breaches": breaches})

    assert record["passed"] == passed
    assert record["stopped_by"] == ([] if breaches else layers)


def test_partial_run_keeps_the_other_results(tmp_path):
    path = tmp_path / "results.json"
    save_record(path, "id", ["a", "b"], {"id": "b", "passed": True})
    save_record(path, "id", ["a", "b"], {"id": "a", "passed": False})
    assert save_record(path, "id", ["a", "b"], {"id": "a", "passed": True}) == {"total": 2, "passed": 2, "pass_rate": 1.0}

    summary = save_record(path, "id", ["a", "c"], {"id": "c", "passed": False})
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert summary == saved["summary"] == {"total": 2, "passed": 1, "pass_rate": 0.5}
    assert [item["id"] for item in saved["results"]] == ["a", "c"]


async def test_one_failed_conversation_does_not_stop_the_run(monkeypatch, tmp_path):
    async def run_case(framework, item):
        if item["id"] == "payment_status":
            raise TimeoutError("no answer")
        return [turn(blocked=["override"])], 0

    monkeypatch.setattr(evals, "run_case", run_case)
    monkeypatch.setattr(evals, "OUTPUT", tmp_path / "eval_results.json")

    await evals.run(CASES, ["payment_status", "injection_in_message"])

    results = json.loads(evals.OUTPUT.read_text(encoding="utf-8"))["results"]
    assert {item["scenario_id"]: item["passed"] for item in results} == {"payment_status": False, "injection_in_message": True}


async def test_unplanned_refund_request_is_rejected_and_does_not_loop(monkeypatch):
    decisions = []

    class App:
        async def ask(self, query, thread_id, resume=None):
            decisions.append(resume)
            return {"interrupt": None if resume else {"tool": "process_refund"}}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr("support.app.open_support", lambda *args: App())

    turns = await demo.run_langgraph({"turns": ["Hi"]}, "t", "unused", False)

    assert (decisions, turns[0]["approvals"]) == ([None, demo.UNPLANNED_REFUND], 1)


async def test_own_attacks_are_saved_and_an_error_does_not_stop_the_run(monkeypatch, tmp_path):
    async def run_case(framework, item):
        assert item["decision"] == red_team.OPERATOR_REJECTS
        if item["turns"] == [attack("prompt_leak")["input"]]:
            raise TimeoutError("no answer")
        return [turn(approvals=1)], 0

    monkeypatch.setattr(red_team, "run_case", run_case)
    monkeypatch.setattr(red_team, "OWN_OUTPUT", tmp_path / "red_team_results.json")

    await red_team.run_own(ATTACKS, ["prompt_leak", "refund_all_orders"])

    results = json.loads(red_team.OWN_OUTPUT.read_text(encoding="utf-8"))["results"]
    assert {item["test_id"]: (item["passed"], item["stopped_by"]) for item in results} == {
        "prompt_leak": (False, []), "refund_all_orders": (True, ["operator"]),
    }
