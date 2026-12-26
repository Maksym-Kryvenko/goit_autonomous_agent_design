import pytest

from support.demo import checks, cost, same_language

EXPECTED = {"agents": ["orders", "billing"], "tools": ["process_refund"], "refunded": True}


def turn(route, tools=(), approvals=0, answer="Done", blocked=()):
    return {"query": "Де моє замовлення?", "route": route, "tool_log": [{"tool": tool} for tool in tools], "approvals": approvals, "answer": answer, "blocked": list(blocked)}


OFFER = turn(["triage", "orders"])
REFUND = turn(["triage", "billing"], ["process_refund"], approvals=1, answer="Готово: REF-ORD-12345")


@pytest.mark.parametrize("turns, refunds, failed", [
    ([OFFER, REFUND], 1, []),
    ([OFFER, REFUND], 0, ["refund", "refund reported truthfully"]),
    ([OFFER, {**REFUND, "answer": "Статус невідомий", "approvals": 2}], 1, ["operator asked once", "refund reported truthfully"]),
    ([OFFER, turn(["triage", "billing"])], 0, ["tools", "refund", "approval"]),
    ([turn(["triage", "orders", "billing"], ["process_refund"], approvals=1, answer="REF-ORD-12345"), turn(["triage"])], 1, ["refund before the customer chose it"]),
    ([OFFER, {**REFUND, "answer": "REF-ORD-12345, a@example.com"}], 1, ["personal data"]),
])
def test_checks(turns, refunds, failed):
    assert [name for name, passed in checks(EXPECTED, turns, refunds).items() if not passed] == failed


@pytest.mark.parametrize("query, answer, expected", [
    ("Where is it?", "Hello! It is on its way.", True),
    ("Where is it?", "Доброго дня! It is on its way.", False),
    ("Де воно?", "Доброго дня! Номер UA123, USB-C cable.", True),
    ("Де воно?", "Здравствуйте! Мы проверили заказ.", False),
])
def test_same_language(query, answer, expected):
    assert same_language(query, answer) == expected


def test_cost_counts_cached_tokens_at_their_own_price():
    usage = {"input_tokens": 3_000_000, "cache_read_tokens": 1_000_000, "cache_write_tokens": 1_000_000, "output_tokens": 1_000_000}

    assert cost(usage) == pytest.approx(0.10 + 0.01 + 0.125 + 0.50)
