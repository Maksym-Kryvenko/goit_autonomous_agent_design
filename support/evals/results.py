"""
JSON files with the results of evals and red-teaming: a summary with the pass rate, and one record per scenario.
"""
import json
from pathlib import Path


def summary(records: list[dict]) -> dict:
    _passed = sum(record["passed"] for record in records)
    return {"total": len(records), "passed": _passed, "pass_rate": round(_passed / len(records), 2) if records else 0}


def save_record(path: Path, key: str, order: list[str], record: dict) -> dict:
    """
    Add or replace one record and return the new summary. Records of scenarios that are not in order any more are dropped.

    It is called after every paid conversation, so a crash or a partial run does not lose the other results.
    """
    _saved = json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else []
    _records = {**{item[key]: item for item in _saved}, record[key]: record}
    _results = [_records[name] for name in order if name in _records]
    _summary = summary(_results)
    path.write_text(json.dumps({"summary": _summary, "results": _results}, ensure_ascii=False, indent=2), encoding="utf-8")
    return _summary
